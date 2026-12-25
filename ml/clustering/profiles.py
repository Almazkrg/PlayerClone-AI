"""Training-session profile vectors with a population fallback for unseen IDs."""
from ml.clustering.models import transform


def build_profiles(model, frame):
    train = frame.loc[frame.split.eq("train")]
    x = transform(model, train)
    vectors = model["scaler"].inverse_transform(x)
    return dict(fields=model["fields"],
                unknown=vectors.mean(axis=0).tolist(),
                players={player: vectors[indices].mean(axis=0).tolist()
                         for player, indices in train.groupby("player_id").indices.items()},
                training_sessions=train.groupby("player_id").size().to_dict())


def lookup(profiles, player_id):
    return dict(zip(profiles["fields"], profiles["players"].get(player_id, profiles["unknown"]), strict=True))
