"""Partition eligible sessions within each player, stratifying by track when feasible."""
from collections import defaultdict
import random


def split_sessions(pairs, seed):
    players = defaultdict(lambda: defaultdict(set))
    for row in pairs:
        players[row["player_id"]][row["session_id"]].add(row["track_id"])
    assignments, insufficient = {}, {}
    for player, sessions in sorted(players.items()):
        if len(sessions) < 3:
            insufficient[player] = sorted(sessions)
            continue
        strata = defaultdict(list)
        for session, tracks in sessions.items():
            strata[tuple(sorted(tracks))].append(session)
        if min(map(len, strata.values())) < 3:
            strata = {(): list(sessions)}
        for tracks, ids in sorted(strata.items()):
            ids.sort()
            random.Random(repr((seed, player, tracks))).shuffle(ids)
            holdout = max(1, len(ids) // 5)
            for split, group in (("validation", ids[:holdout]), ("test", ids[holdout:2*holdout]),
                                 ("train", ids[2*holdout:])):
                assignments.update(dict.fromkeys(group, split))
    return assignments, insufficient
