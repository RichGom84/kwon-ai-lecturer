# 인천공항 활주로 TTS

- `incheon_runway_script.txt` : 나레이션 원고
- `incheon_runway_tts.mp3` : 생성된 음성 (22.05kHz, 약 1분 11초)
- `make_tts.py` : 오프라인 생성 스크립트

## 재생성 방법

```bash
apt-get install -y espeak-ng ffmpeg
pip install onnxruntime numpy
# 모델: MycroftAI/mimic3-voices 저장소의 voices/ko_KO/kss_low (generator.onnx, phonemes.txt)
python3 tts/make_tts.py <model_dir> tts/incheon_runway_script.txt out.wav
ffmpeg -i out.wav -codec:a libmp3lame -q:a 2 tts/incheon_runway_tts.mp3
```

음성 모델은 KSS 데이터셋 기반 VITS(mimic3 `ko_KO/kss_low`)이며, 음소 변환은 espeak-ng 한국어 음성을 사용합니다.
