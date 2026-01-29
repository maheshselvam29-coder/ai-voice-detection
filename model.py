import numpy as np

def predict_voice(features):
    variance = np.var(features)

    if variance < 20:
        return (
            "AI-Generated",
            0.87,
            "Voice is too smooth and lacks natural human variations"
        )
    else:
        return (
            "Human-Generated",
            0.91,
            "Voice has natural pitch and energy fluctuations"
        )
