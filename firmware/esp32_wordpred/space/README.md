---
title: ESP32 Word Predictor
emoji: ⌨️
colorFrom: green
colorTo: gray
sdk: static
pinned: false
license: cc-by-4.0
models:
- jmclean/esp32-word-predictor
short_description: Next-word suggestions from a 1.4 MB model, as on an ESP32
---

Try the [ESP32 word predictor](https://huggingface.co/jmclean/esp32-word-predictor) in your browser: a keyboard with a bar of five suggested next words. The page loads the board's own `words.bin` (kept here as base64 text, `words.bin.b64`, so the Space serves it itself) and runs the same arithmetic in JavaScript, so it suggests the same words as an M5Stack CoreS3. Nothing you type leaves the page.

The code for the board is at [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai/tree/main/firmware/esp32_wordpred). Add `?check` to the page's address to compare it with the board's check sentences.
