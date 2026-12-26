- `OpenAICompatibleAdapter` and `toOpenAIMessages` take a `toolResultImages`
  option (default `'text-only'`, the existing wire: the constant placeholder
  stays in the `role: 'tool'` message and no image part is sent). With
  `'native'`, a tool result's images are lifted out of the tool message —
  where `JSON.stringify` used to turn base64 or a URL into text the model
  cannot see — and sent as `image_url` parts on ONE user message after the run
  of tool messages: every `image` (base64 or URL source, MCP-shaped
  `{ type: 'image', data, mimeType }`) and `generated_image` block that
  encodes, the tool text keeping an indexed placeholder (`image 1 of N`) and
  each image preceded by a text part naming its index and tool call
  (`[image 1 of 2, from tool call shot_1]`). Parallel tool results split over
  messages, or merged with a follow-up user message, become one run: every
  tool message first, then one user message holding the labelled images
  followed by the other user content. Image-free tool results are
  byte-identical and add no message. A block that cannot be encoded keeps its
  specific placeholder text ("its data is not a JPEG, PNG, GIF or WebP
  image…", or `TOOL_RESULT_IMAGE_UNSUPPORTED_PLACEHOLDER` when the block
  carries nothing readable as an image) and is not lifted.
  `ToolResultImageMode` is exported from the package root. Opting in
  serializes a history that holds an image tool result differently, which
  costs one prompt-cache miss on servers that cache prefixes; after that,
  every request that replays the image pays for its tokens. Use `'native'`
  only with a model and server that accept image parts — some reject the
  part, and Mistral's endpoint rejects a user message directly after a tool
  message.
