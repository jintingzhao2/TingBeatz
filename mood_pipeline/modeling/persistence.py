from pathlib import Path
import joblib


def save_model(model, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)


def load_or_train(build, path: str):
    if Path(path).exists():
        return load_model(path=path)
    model = build()
    save_model(model=model, path=path)
    return model
