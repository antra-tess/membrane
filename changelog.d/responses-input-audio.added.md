- **Responses audio input.** An audio block in a user message now goes to the
  OpenAI Responses API as an `input_audio` part (a `data:` URL), on both paths:
  `OpenAIResponsesFormatter`, and `OpenAIResponsesAPIAdapter` in subscription
  mode, which sent a `NativeFormatter` audio block as built (part of #226). It
  goes as audio only to a model `responsesModelTakesAudio` names
  (`gpt-6.3-astra`); any other model gets a short note in each clip's place,
  so one clip in the history can't make every request refuse. Audio stays in
  the history and goes out again with each request, so only the newest clips
  that fit stay attached (`MEMBRANE_AUDIO_MAX_LIVE`, default 4;
  `MEMBRANE_AUDIO_MAX_LIVE_BYTES`, default 40 MiB, and always under
  `MEMBRANE_MAX_REQUEST_BYTES`), and each older one becomes a note. Formats
  the API doesn't take (flac, aac) become a note too. A tool result's audio is
  unchanged (#225).
