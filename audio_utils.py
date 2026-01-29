import base64
import io
from pydub import AudioSegment
import librosa
import numpy as np

def base64_to_features(base64_audio):
    audio_bytes = base64.b64decode(base64_audio)

    audio = AudioSegment.from_file(
        io.BytesIO(audio_bytes),
        format="mp3"
    )

    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)

    samples = np.array(audio.get_array_of_samples()).astype(float)

    mfcc = librosa.feature.mfcc(
        y=samples,
        sr=16000,
        n_mfcc=13
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    return mfcc_mean
