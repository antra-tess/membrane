- An image over the Claude API's per-image limits goes as a note instead of the image. The limits come from the vision docs:
  - size: 10 MB of base64 on the Anthropic adapter, 5 MB on Bedrock;
  - dimensions: 8000 px per side, or 3000 px per side for every image of a request with more than 20 image and document blocks, tool results' included.
  Before, such an image made the API refuse the whole request, and every later request too while the image stayed in an agent's history.
- Width and height are read from the PNG, JPEG, GIF or WebP header without decoding the image (`imageDimensions`). An image whose header holds no size is sent as before.
- `imageForRequest` takes the limits as an optional fourth argument (`ImageLimits`). The constants are exported from `utils/image-media`.
