help:
    just --list

midi midi:
    fluidsynth -ni -F "{{midi}}.wav" /usr/share/sounds/sf2/MuseScore_General_Full.sf2 "{{midi}}"
    flac -8 --verify "{{midi}}.wav" -o "{{midi}}.flac"
    rm "{{midi}}.wav"

run *args:
    cargo run --release -- {{args}}
