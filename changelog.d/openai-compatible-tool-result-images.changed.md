- `OpenAICompatibleAdapter` sends a tool result's images to the model instead of
  replacing them with the text-only placeholder. A Chat Completions
  `role: 'tool'` message carries text, so the tool message keeps the result's
  text (with a short note where an image was) and each image the request can
  encode — `image` with a base64 or URL source, MCP-shaped
  `{ type: 'image', data, mimeType }` — follows as an `image_url` part on a
  user message right after the tool messages. Image-free tool results are
  byte-identical to before, and an image that cannot be encoded stays the
  constant placeholder and is not lifted. Callers pointed at a model that
  cannot accept image input should construct the adapter with
  `toolResultImages: 'text-only'`, which keeps the old text-only wire — some
  servers reject a request that carries an `image_url` part.
