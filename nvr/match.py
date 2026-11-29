#!/usr/bin/env python3
# The LIGHT stage of person detection: pure vector operations over ALREADY-extracted embeddings.
# No decode, no model inference — just Oracle 23ai VECTOR_DISTANCE over what Stage 1 already stored.
# This is what the feedback loop and the (future) tagging UI call.
#
# Stage 1 (heavy, once/frame): detect.py/detect_service.py -> detections{ts,seg_id,box,score,embedding}.
# Stage 2 (light, on demand): tag() records a user's label; rematch() re-assigns unconfirmed detections
# to the nearest CONFIRMED known person. Re-running it after each new tag is cheap and never touches
# the camera, the recorder, or the models.
import os, sys
import oracledb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adb

DEFAULT_THR = float(os.environ.get("DET_MATCH", "0.28"))   # cosine distance < this => same person
TRAIN_MIN_SCORE = float(os.environ.get("DET_TRAIN_SCORE", "0.5"))   # gallery crop must be >= this confident
TRAIN_MIN_FOCUS = float(os.environ.get("DET_TRAIN_FOCUS", "0.08"))  # ...this sharp (detect.focus_score)
TRAIN_MAX_BOXFRAC = float(os.environ.get("DET_TRAIN_BOXFRAC", "0.75"))  # ...and not an extreme close-up
#   (box fills >75% of a frame dimension: a partial/distorted person, or a big-box false positive). Good
#   full-body standing crops sit ~0.5-0.7, so this trims only the extreme tail.
PROTO_FLOOR = int(os.environ.get("DET_PROTO_FLOOR", "4"))   # keep at least this many; below it, relax the gate
PROTO_K = int(os.environ.get("DET_PROTO_K", "16"))         # prototype centroids per known person (gallery size)
APPROX_K = int(os.environ.get("DET_APPROX_K", "1000"))     # per-proto candidate fan-out for the vector index
SUPPRESS_THR = float(os.environ.get("DET_SUPPRESS", "0.22"))  # TIGHTER cosine gate for auto-hiding a match to
#   the reserved 'not a person' gallery. Deliberately well below DET_MATCH: a dismissed static false positive
#   (a bucket, a bag) re-detects near-identically, so its members sit ~0.1 from their hidden prototype, while a
#   real person sits >0.3 from that junk — so this suppresses the recurring false positive but never a person.


# ---- prototype gallery: a few spherical-k-means centroids per known person, kept in person_protos.
# Matching against these (not every confirmed crop) bounds the gallery and denoises it, while centroids
# (unlike farthest-point medoids) stay central so recall holds: measured ~97% self-coverage at K=8,
# 100% at K=16 on real data. rebuild after any change to a person's confirmed set. numpy is imported
# lazily so the light detect-api process only pays for it when a tag actually happens.
def _skmeans(E, K, iters=15):
    import numpy as np
    n = len(E)
    if n <= K:
        return E.copy()
    rng = np.random.default_rng(0)
    C = E[rng.choice(n, K, replace=False)].copy()
    for _ in range(iters):
        a = (E @ C.T).argmax(1)
        NC = C.copy()
        for k in range(K):
            m = E[a == k]
            if len(m):
                v = m.sum(0)
                NC[k] = v / (np.linalg.norm(v) + 1e-9)     # re-normalize: cosine (spherical) k-means
        C = NC
    return C


def rebuild_protos(cur, identity_id=None):
    """Recompute prototype centroids for one identity (or all known + hidden). Replaces that identity's
    rows in person_protos. Cheap: an identity has at most a few hundred confirmed crops. The hidden
    'not a person' identity is included so its prototypes drive auto-suppression (see nearest_proto)."""
    import numpy as np, array
    if identity_id is not None:
        cur.execute("SELECT id, kind FROM identities WHERE id = :1", [int(identity_id)])
    else:
        cur.execute("SELECT id, kind FROM identities WHERE kind IN ('known', 'hidden')")
    idents = [(int(r[0]), r[1]) for r in cur.fetchall()]
    for iid, kind in idents:
        cur.execute("DELETE FROM person_protos WHERE identity_id = :1", [iid])
        if kind == "known":
            # TRAINING GATE: a known person's gallery is built ONLY from manually-confirmed crops that are
            # also confident, sharp and not an extreme close-up — blurry / low-score / zoomed crops drag the
            # centroid and mis-match future detections. NULL focus/boxfrac (not yet backfilled) passes.
            # A MANUAL PICK overrides the gate: train_pick=1 forces a crop IN, train_pick=0 forces it OUT,
            # NULL leaves it to the gate (Training Data page).
            cur.execute("""SELECT embedding FROM detections
                           WHERE identity_id = :1 AND confirmed = 1 AND embedding IS NOT NULL
                             AND ( train_pick = 1
                                   OR ( train_pick IS NULL
                                        AND score >= :2
                                        AND (focus IS NULL OR focus >= :3)
                                        AND (boxfrac IS NULL OR boxfrac <= :4) ) )""",
                        [iid, TRAIN_MIN_SCORE, TRAIN_MIN_FOCUS, TRAIN_MAX_BOXFRAC])
            rows = cur.fetchall()
            if len(rows) < PROTO_FLOOR:           # gate left too little: fall back to all confirmed (still
                cur.execute("""SELECT embedding FROM detections WHERE identity_id = :1 AND confirmed = 1
                               AND embedding IS NOT NULL
                               AND (train_pick IS NULL OR train_pick = 1)""", [iid])  # honouring manual excludes
                rows = cur.fetchall()             # so a person with only poor crops still gets a (weaker) gallery
        else:
            # hidden 'not a person': keep its junk prototypes as-is — they EXIST to match recurring junk,
            # so the quality gate (which would discard them) must not apply here.
            cur.execute("SELECT embedding FROM detections WHERE identity_id = :1 AND confirmed = 1 AND embedding IS NOT NULL", [iid])
            rows = cur.fetchall()
        if not rows:
            continue
        E = np.asarray([np.asarray(r[0], np.float32) for r in rows])
        P = _skmeans(E, PROTO_K)
        cur.executemany("INSERT INTO person_protos (identity_id, embedding) VALUES (:1, :2)",
                        [(iid, array.array("f", p.tolist())) for p in P])


def nearest_proto(cur, emb, thr=DEFAULT_THR, suppress_thr=SUPPRESS_THR):
    """Nearest prototype to an embedding -> its identity_id, or None. The live match for each new
    detection. Known people match within `thr`; failing that, the reserved hidden ('not a person')
    gallery matches within a TIGHTER `suppress_thr` — so a learned false positive is auto-suppressed,
    but a real person (always well outside suppress_thr of junk) is never hidden. Known wins ties."""
    cur.execute("""SELECT p.identity_id, VECTOR_DISTANCE(p.embedding, :e, COSINE) d
                   FROM person_protos p JOIN identities i ON i.id = p.identity_id
                   WHERE i.kind = 'known' ORDER BY d FETCH FIRST 1 ROWS ONLY""", {"e": emb})
    r = cur.fetchone()
    if r and r[1] is not None and r[1] < thr:
        return int(r[0])
    cur.execute("""SELECT p.identity_id, VECTOR_DISTANCE(p.embedding, :e, COSINE) d
                   FROM person_protos p JOIN identities i ON i.id = p.identity_id
                   WHERE i.kind = 'hidden' ORDER BY d FETCH FIRST 1 ROWS ONLY""", {"e": emb})
    r = cur.fetchone()
    return int(r[0]) if r and r[1] is not None and r[1] < suppress_thr else None


def get_or_create_identity(cur, name):
    cur.execute("SELECT id FROM identities WHERE name = :1", [name])
    row = cur.fetchone()
    if row:
        return int(row[0])
    idv = cur.var(oracledb.NUMBER)
    cur.execute("INSERT INTO identities (name, kind) VALUES (:1, 'known') RETURNING id INTO :2", [name, idv])
    return int(idv.getvalue()[0])


def tag(cur, detection_id, name):
    """User feedback: label a detection as a named (known) person. 'confirmed' marks it ground truth
    that rematch() will never overwrite and will match future/past detections against."""
    ident = get_or_create_identity(cur, name)
    cur.execute("UPDATE detections SET identity_id = :1, confirmed = 1 WHERE id = :2", [ident, detection_id])
    cur.execute("INSERT INTO labels (detection_id, identity_id, action) VALUES (:1, :2, 'name')",
                [detection_id, ident])
    return ident


def tag_cluster(cur, detection_id, name):
    """Tag a whole duplicate-group at once: assign `name`'s identity to EVERY detection sharing this
    one's cluster_id and CONFIRM them all. Falls back to the single detection when it isn't clustered.

    Why confirm the whole group (not just the tapped crop): the user has asserted the group is this
    person, and tag() runs rematch() straight after. rematch re-evaluates every confirmed=0 row and
    nulls the ones with no near KNOWN match — so if the group were left unconfirmed, any member whose
    embedding sits past the re-ID threshold from the tapped crop would be stripped back to unknown,
    leaving the tag on only one. confirmed=1 makes the group label stick and seeds future re-ID.

    Claim every UNKNOWN member of the group (identity_id IS NULL, confirmed or not) plus unconfirmed and
    already-this-identity ones — but never a crop the user confirmed to a DIFFERENT KNOWN person. Unknown
    members can be confirmed=1 (an unassign asserts "unknown, don't auto-assign"); re-clustering can still
    group them here, and a group tag is the user asserting the WHOLE group is this person, so they count."""
    ident = get_or_create_identity(cur, name)
    cur.execute("SELECT cluster_id FROM detections WHERE id = :1", [detection_id])
    row = cur.fetchone()
    cid = row[0] if row else None
    if cid is not None:
        cur.execute("""UPDATE detections SET identity_id = :ident, confirmed = 1
                       WHERE cluster_id = :cid
                         AND (identity_id IS NULL OR confirmed = 0 OR identity_id = :ident)""",
                    {"ident": ident, "cid": cid})
    cur.execute("UPDATE detections SET identity_id = :1, confirmed = 1 WHERE id = :2", [ident, detection_id])
    cur.execute("INSERT INTO labels (detection_id, identity_id, action) VALUES (:1, :2, 'name')",
                [detection_id, ident])
    return ident


def reject(cur, detection_id):
    """User feedback: this auto-label is wrong. Clear it and remember the correction."""
    cur.execute("INSERT INTO labels (detection_id, action) VALUES (:1, 'reject')", [detection_id])
    cur.execute("UPDATE detections SET identity_id = NULL WHERE id = :1 AND confirmed = 0", [detection_id])


def unassign(cur, detection_id):
    """Remove ONE detection from whatever identity it's on — used when the user prunes a wrong crop from a
    tagged person. The removal must STICK even when the crop genuinely resembles that person: a wrong match
    happens precisely because the crop is within the re-ID threshold of the person's centroid, so leaving it
    confirmed=0 would let the immediately-following rematch() re-claim it to the very same person (the "I
    removed it but it came back, count's 2 again" bug). So we mark it confirmed=1 with identity_id=NULL: a
    user-asserted "this is an unknown, do not auto-assign it". rematch() only re-evaluates confirmed=0 rows,
    so it never touches this one; rebuild_protos() only reads confirmed=1 rows that HAVE an identity, so a
    confirmed-but-unidentified row seeds no gallery. The crop drops back into the Unknown pool where it can
    be dismissed or tagged correctly.

    Also DETACH it into its own cluster (cluster_id = id): it no longer shares the old group's cluster_id,
    so re-tagging this one crop to another person can't drag its former cluster-mates with it. Because it is
    confirmed=1, _cluster() PINS it (skips it) on every later pass, so the detachment sticks instead of being
    re-merged by embedding — the removal is remembered."""
    cur.execute("INSERT INTO labels (detection_id, action) VALUES (:1, 'remove')", [detection_id])
    # train_pick is a per-person training override; the crop is leaving the person, so clear it too —
    # otherwise a stale include/exclude flag lingers and would resurface if it's ever re-tagged here.
    cur.execute("UPDATE detections SET identity_id = NULL, confirmed = 1, cluster_id = id, train_pick = NULL WHERE id = :1",
                [detection_id])


def rename(cur, ident_id, name):
    """Rename an identity. If `name` already belongs to another known person, MERGE into them: move this
    identity's detections and labels over and drop the now-empty identity. Returns the surviving id."""
    cur.execute("SELECT id FROM identities WHERE name = :1 AND kind = 'known' AND id <> :2", [name, ident_id])
    row = cur.fetchone()
    if row:
        target = int(row[0])
        cur.execute("UPDATE detections SET identity_id = :1 WHERE identity_id = :2", [target, ident_id])
        cur.execute("UPDATE labels SET identity_id = :1 WHERE identity_id = :2", [target, ident_id])
        cur.execute("DELETE FROM person_protos WHERE identity_id = :1", [ident_id])  # drop merged-away gallery
        cur.execute("DELETE FROM identities WHERE id = :1", [ident_id])
        return target
    cur.execute("UPDATE identities SET name = :1 WHERE id = :2", [name, ident_id])
    return ident_id


HIDDEN = "·not-a-person·"     # reserved identity for dismissed (non-person / junk) groups


def dismiss_cluster(cur, detection_id):
    """'Not a person' feedback: move this detection's whole duplicate-group out of the unknown pool
    by assigning it to a reserved hidden identity (kind='hidden', never shown as a known person).

    confirmed=1 so the dismissal STICKS: a later tag() runs rematch(), which re-evaluates every
    confirmed=0 row — a dismissed-but-unconfirmed group would have no near KNOWN match and get nulled
    straight back to unknown. rematch only matches against kind='known', so a confirmed hidden row is
    never used to auto-hide a real person near the junk cluster."""
    cur.execute("SELECT id FROM identities WHERE name = :1 AND kind = 'hidden'", [HIDDEN])
    row = cur.fetchone()
    if row:
        hid = int(row[0])
    else:
        idv = cur.var(oracledb.NUMBER)
        cur.execute("INSERT INTO identities (name, kind) VALUES (:1, 'hidden') RETURNING id INTO :2",
                    [HIDDEN, idv])
        hid = int(idv.getvalue()[0])
    cur.execute("SELECT cluster_id FROM detections WHERE id = :1", [detection_id])
    r = cur.fetchone()
    cid = r[0] if r else None
    if cid is not None:
        # Claim every unknown member (identity NULL, confirmed or not) + already-hidden — but don't hide a crop the user confirmed
        # as a real known person that happens to share this cluster_id.
        cur.execute("""UPDATE detections SET identity_id = :hid, confirmed = 1
                       WHERE cluster_id = :cid
                         AND (identity_id IS NULL OR confirmed = 0 OR identity_id = :hid)""",
                    {"hid": hid, "cid": cid})
    cur.execute("UPDATE detections SET identity_id = :1, confirmed = 1 WHERE id = :2", [hid, detection_id])
    cur.execute("INSERT INTO labels (detection_id, action) VALUES (:1, 'dismiss')", [detection_id])


def rematch(cur, thr=DEFAULT_THR, suppress_thr=SUPPRESS_THR):
    """(Re)assign every UNCONFIRMED detection to the nearest matching PROTOTYPE, nulling those that match
    none. Known people match within `thr`; the hidden 'not a person' gallery auto-suppresses within the
    tighter `suppress_thr`, and only where no known person matched (known wins). Returns rows (re)assigned.
    Confirmed rows are untouched.

    EXACT over numpy: the unconfirmed pool is small (a few thousand), so one bulk read of its embeddings
    plus a matmul against the (few) prototypes is both faster than per-prototype index queries AND exact —
    the true nearest, with no APPROX_K fan-out to tune or to silently drop matches. Streamed in chunks so
    memory stays bounded as the pool grows. Cosine distance = 1 - dot of L2-normalized vectors, matching
    Oracle's VECTOR_DISTANCE(..., COSINE); verified identical assignments to the old index path on live data."""
    import numpy as np
    cur.execute("UPDATE detections SET identity_id = NULL WHERE confirmed = 0")   # clear stale auto-labels
    cur.execute("""SELECT p.identity_id, i.kind, p.embedding FROM person_protos p
                   JOIN identities i ON i.id = p.identity_id""")
    protos = cur.fetchall()

    def stack(kind):
        ps = [(int(iid), emb) for iid, k, emb in protos if k == kind]
        if not ps:
            return None, None
        P = np.asarray([np.asarray(e, np.float32) for _, e in ps])
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
        return P, np.asarray([iid for iid, _ in ps])

    KP, KID = stack("known")
    HP, HID = stack("hidden")
    final = {}
    cur.execute("SELECT id, embedding FROM detections WHERE confirmed = 0 AND embedding IS NOT NULL")
    while True:
        rows = cur.fetchmany(4000)
        if not rows:
            break
        ids = [int(r[0]) for r in rows]
        E = np.asarray([np.asarray(r[1], np.float32) for r in rows])
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9

        def nearest(P, IDv, lim):                         # per row: nearest proto of this kind, if within lim
            D = 1.0 - E @ P.T                             # (rows, protos) cosine distance
            j = D.argmin(axis=1)
            d = D[np.arange(len(ids)), j]
            return d, IDv[j]

        if HP is not None:                                # hidden suppression where no known person matches
            hd, hi = nearest(HP, HID, suppress_thr)
            for n, did in enumerate(ids):
                if hd[n] < suppress_thr:
                    final[did] = int(hi[n])
        if KP is not None:                                # a known person always overrides hidden
            kd, ki = nearest(KP, KID, thr)
            for n, did in enumerate(ids):
                if kd[n] < thr:
                    final[did] = int(ki[n])
    if final:
        cur.executemany("UPDATE detections SET identity_id = :1 WHERE id = :2 AND confirmed = 0",
                        [(iid, did) for did, iid in final.items()])
    return len(final)


def summary(cur):
    cur.execute("""SELECT NVL(i.name, '(unknown)') who, COUNT(*) n
                   FROM detections d LEFT JOIN identities i ON i.id = d.identity_id
                   GROUP BY NVL(i.name, '(unknown)') ORDER BY n DESC""")
    return cur.fetchall()


if __name__ == "__main__":
    orc = adb.connect(); cur = orc.cursor()
    if len(sys.argv) >= 4 and sys.argv[1] == "tag":
        print("tagged -> identity", tag(cur, int(sys.argv[2]), sys.argv[3])); orc.commit()
    elif len(sys.argv) >= 2 and sys.argv[1] == "rematch":
        thr = float(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_THR
        print("rematched", rematch(cur, thr), "detection(s)"); orc.commit()
    elif len(sys.argv) >= 2 and sys.argv[1] == "summary":
        for who, n in summary(cur):
            print(f"  {who}: {n}")
    else:
        sys.exit("usage: match.py tag <detection_id> <name> | rematch [thr] | summary")
