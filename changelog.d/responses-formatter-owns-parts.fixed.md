- `OpenAIResponsesFormatter` now registers the parts it builds with the round's
  fidelity record, as `NativeFormatter` does. An adapter's report about one of
  them (an `input_image` placeholder, an audio note) is attributed to its
  message, so the round's fidelity stays `established` instead of `unknown`.
