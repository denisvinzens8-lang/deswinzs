# Deswinzs – 30s příběhové video

`deswinzs_pribeh.mp4` – 1080×1920, 30 fps, ~30 s, voiceover CZ + hudba + SFX (vše vygenerované, bez copyrightu).

## Jak přegenerovat
1. Voiceover (Piper, hlas `cs_CZ-jirka-medium`) – pro každý řádek z `vo_lines.json` pole `tts`:
   `echo "<tts>" | python3 -m piper -m cs_CZ-jirka-medium.onnx -f raw.wav --length-scale 0.74`
   a ořez ticha + převzorkování na 44.1 kHz: `ffmpeg -i raw.wav -af "silenceremove=...,areverse,..." -ar 44100 <id>.wav`
2. `python3 make_video.py --vo-dir <složka s wav> --out deswinzs_pribeh.mp4`

Text titulků = pole `text`, výslovnost hlasu = pole `tts` (fonetický přepis anglických slov).
