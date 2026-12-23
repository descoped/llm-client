package llmclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

// ImageGenerator makes an image from a text, or from a text and images, with the provider's credential, limiter,
// retry policy and observer (spec §7.4). Provider.ImageGenerator gives it out; closing the provider ends it.
type ImageGenerator interface {
	// GenerateImage returns at least one image of what req.Prompt says.
	GenerateImage(ctx context.Context, req ImageRequest) (*ImageResponse, error)
}

// ImageSize is the size of an image in pixels.
type ImageSize struct {
	Width  uint32 `json:"width"`
	Height uint32 `json:"height"`
}

func (s *ImageSize) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("width", "height"))
	if err != nil {
		return err
	}
	width, err := decodeOptional[uint32](raw, "width")
	if err != nil {
		return err
	}
	height, err := decodeOptional[uint32](raw, "height")
	if err != nil {
		return err
	}
	if width == nil || height == nil {
		return errors.New("image size needs a width and a height")
	}
	*s = ImageSize{Width: *width, Height: *height}
	return nil
}

// ImageBackground is what is behind the subject of a made image.
type ImageBackground string

const (
	ImageBackgroundOpaque      ImageBackground = "opaque"
	ImageBackgroundTransparent ImageBackground = "transparent"
)

// AllImageBackgrounds returns every closed variant of ImageBackground.
func AllImageBackgrounds() []ImageBackground {
	return []ImageBackground{ImageBackgroundOpaque, ImageBackgroundTransparent}
}

func (b ImageBackground) IsValid() bool {
	switch b {
	case ImageBackgroundOpaque, ImageBackgroundTransparent:
		return true
	}
	return false
}

// ImageFormat is the file format of a made image.
type ImageFormat string

const (
	ImageFormatPNG  ImageFormat = "png"
	ImageFormatJPEG ImageFormat = "jpeg"
	ImageFormatWebP ImageFormat = "webp"
)

// AllImageFormats returns every closed variant of ImageFormat.
func AllImageFormats() []ImageFormat {
	return []ImageFormat{ImageFormatPNG, ImageFormatJPEG, ImageFormatWebP}
}

func (f ImageFormat) IsValid() bool {
	switch f {
	case ImageFormatPNG, ImageFormatJPEG, ImageFormatWebP:
		return true
	}
	return false
}

// ImageRequest holds an image to make or to change with ImageGenerator.GenerateImage (spec §7.4).
type ImageRequest struct {
	Model string `json:"model"`
	// Prompt says what the image shows, or what to change.
	Prompt string `json:"prompt"`
	// Images are images to edit or to work from.
	Images []MediaSource `json:"images,omitempty"`
	// Size is in pixels. Gemini takes AspectRatio and Resolution instead.
	Size *ImageSize `json:"size,omitempty"`
	// AspectRatio is the shape, such as "16:9".
	AspectRatio *string `json:"aspect_ratio,omitempty"`
	// Resolution is the size class that goes with a shape, such as "2K".
	Resolution *string `json:"resolution,omitempty"`
	// Quality is in the provider's own words, such as "low" or "high".
	Quality      *string          `json:"quality,omitempty"`
	Background   *ImageBackground `json:"background,omitempty"`
	OutputFormat *ImageFormat     `json:"output_format,omitempty"`
	// Count is how many images to make; the provider decides when it is nil.
	Count *uint32 `json:"count,omitempty"`
	// Seed asks for the same image again, where the server honours it. At most 2^53 - 1.
	Seed *uint64 `json:"seed,omitempty"`
	// ProviderOptions are settings of the provider that the request has no field for, by its own names (spec §7).
	ProviderOptions map[string]any `json:"provider_options,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *ImageRequest) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("ImageRequest", &err)
	raw, err := decodeStrictObject(data, allowedKeys("model", "prompt", "images", "size", "aspect_ratio",
		"resolution", "quality", "background", "output_format", "count", "seed", "provider_options"))
	if err != nil {
		return err
	}
	var out ImageRequest
	for key, target := range map[string]*string{"model": &out.Model, "prompt": &out.Prompt} {
		text, err := decodeOptionalString(raw, key)
		if err != nil {
			return err
		}
		if text == nil {
			return fmt.Errorf("image request missing required field %q", key)
		}
		*target = *text
	}
	images, err := decodeOptional[[]json.RawMessage](raw, "images")
	if err != nil {
		return err
	}
	if images != nil {
		for _, image := range *images {
			source, err := UnmarshalMediaSource(image)
			if err != nil {
				return err
			}
			out.Images = append(out.Images, source)
		}
	}
	if out.Size, err = decodeOptional[ImageSize](raw, "size"); err != nil {
		return err
	}
	var background, format *string
	for key, target := range map[string]**string{
		"aspect_ratio": &out.AspectRatio, "resolution": &out.Resolution, "quality": &out.Quality,
		"background": &background, "output_format": &format,
	} {
		if *target, err = decodeOptionalString(raw, key); err != nil {
			return err
		}
	}
	out.Background = (*ImageBackground)(background)
	if out.Background != nil && !out.Background.IsValid() {
		return fmt.Errorf("unknown image background %q", *background)
	}
	out.OutputFormat = (*ImageFormat)(format)
	if out.OutputFormat != nil && !out.OutputFormat.IsValid() {
		return fmt.Errorf("unknown image format %q", *format)
	}
	if out.Count, err = decodeOptional[uint32](raw, "count"); err != nil {
		return err
	}
	if out.Seed, err = decodeOptional[uint64](raw, "seed"); err != nil {
		return err
	}
	if out.ProviderOptions, err = decodeProviderOptions(raw); err != nil {
		return err
	}
	*r = out
	return nil
}

// GeneratedImage is one image of an ImageResponse.
type GeneratedImage struct {
	// MediaType is the IANA media type, such as image/png.
	MediaType string `json:"media_type"`
	// Data is the file's bytes.
	Data []byte `json:"data"`
}

// MarshalJSON writes the JSON form, with the bytes as base64.
func (i GeneratedImage) MarshalJSON() ([]byte, error) {
	type form GeneratedImage
	i.Data = listOrEmpty(i.Data)
	return json.Marshal(form(i))
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (i *GeneratedImage) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("GeneratedImage", &err)
	raw, err := decodeStrictObject(data, allowedKeys("media_type", "data"))
	if err != nil {
		return err
	}
	var out GeneratedImage
	if out.MediaType, err = decodeRequired[string](raw, "media_type"); err != nil {
		return err
	}
	if out.Data, err = decodeBytes(raw, "data"); err != nil {
		return err
	}
	*i = out
	return nil
}

func (i GeneratedImage) String() string {
	return fmt.Sprintf("{%s <%d bytes>}", i.MediaType, len(i.Data))
}

// ImageUsage is what the provider counted for one GenerateImage call; a field is nil when the provider does not
// report it.
type ImageUsage struct {
	InputTokens  *uint64 `json:"input_tokens,omitempty"`
	OutputTokens *uint64 `json:"output_tokens,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form, at least one count; a refusal is a configuration error (spec §1.5).
func (u *ImageUsage) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("ImageUsage", &err)
	in, out, err := decodeInputAndOutputTokens(data)
	if err != nil {
		return err
	}
	*u = ImageUsage{InputTokens: in, OutputTokens: out}
	return nil
}

// ImageResponse is the images of an ImageRequest.
type ImageResponse struct {
	// Images holds at least one.
	Images []GeneratedImage `json:"images"`
	// Model is the model the provider names in its answer, nil when it names none.
	Model *string `json:"model,omitempty"`
	// Usage is nil when the provider reports no count.
	Usage         *ImageUsage    `json:"usage,omitempty"`
	UpstreamRoute *UpstreamRoute `json:"upstream_route,omitempty"`
}

// MarshalJSON writes the JSON form.
func (r ImageResponse) MarshalJSON() ([]byte, error) {
	type form ImageResponse
	r.Images = listOrEmpty(r.Images)
	return json.Marshal(form(r))
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *ImageResponse) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("ImageResponse", &err)
	raw, err := decodeStrictObject(data, allowedKeys("images", "model", "usage", "upstream_route"))
	if err != nil {
		return err
	}
	var out ImageResponse
	if out.Images, err = decodeRequired[[]GeneratedImage](raw, "images"); err != nil {
		return err
	}
	if out.Model, err = decodeOptionalString(raw, "model"); err != nil {
		return err
	}
	if out.Usage, err = decodeOptional[ImageUsage](raw, "usage"); err != nil {
		return err
	}
	if out.UpstreamRoute, err = decodeOptional[UpstreamRoute](raw, "upstream_route"); err != nil {
		return err
	}
	*r = out
	return nil
}

// httpImageGenerator is the image generator of every adapter that has one. It reaches into its provider, which
// keeps the only copy of the secret and can be closed.
type httpImageGenerator struct {
	kind          ProviderKind
	egress        *httpEgress
	checkOpen     func(ctx context.Context) error
	url           func(req ImageRequest) (string, error)
	body          func(req ImageRequest) (callBody, error)
	applyHeaders  func(req *http.Request, stream bool) error
	classifyError func(r errorResponse, model string) *LlmProviderError
	read          func(raw []byte, model string) (*ImageResponse, error)
	readUsage     usageReader
}

func (g *httpImageGenerator) GenerateImage(ctx context.Context, req ImageRequest) (*ImageResponse, error) {
	if err := g.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := checkImageRequest(g.kind, req); err != nil {
		return nil, err
	}
	payload, err := g.body(req)
	if err != nil {
		return nil, err
	}
	return unaryCall(g.egress, ctx, generateImageCall(req.Model, g.readUsage),
		// Built at each attempt, once admitted (spec §6.2.1).
		attemptPost{
			request:     req,
			url:         func() (string, error) { return g.url(req) },
			encode:      payload.encode,
			headers:     func(r *http.Request) error { return g.applyHeaders(r, false) },
			contentType: payload.contentType,
		}.build,
		func(r errorResponse) *LlmProviderError { return g.classifyError(r, req.Model) },
		func(raw []byte) (*ImageResponse, error) { return g.read(raw, req.Model) },
		imageCallUsage,
	)
}

// imageCallUsage is the tokens of a GenerateImage call as an event and a limiter get them, nil when the provider
// reports none.
func imageCallUsage(resp *ImageResponse) *TokenUsage {
	if resp.Usage == nil {
		return nil
	}
	return countedTokens(resp.Usage.InputTokens, resp.Usage.OutputTokens)
}

// maxImageSeed is the largest integer that every JSON reader holds exactly (RFC 8259 §6).
const maxImageSeed = 1<<53 - 1

// checkImageRequest runs the checks of the request before any HTTP call, in the spec's order.
func checkImageRequest(kind ProviderKind, req ImageRequest) error {
	for _, check := range []struct {
		refused bool
		message string
	}{
		{strings.TrimSpace(req.Model) == "", "request.model must not be empty"},
		{req.Prompt == "", "request.prompt must not be empty"},
		{req.Size != nil && (req.Size.Width < 1 || req.Size.Height < 1), "request.size must be at least 1 pixel each way"},
		{req.AspectRatio != nil && *req.AspectRatio == "", "request.aspect_ratio must not be empty"},
		{req.Resolution != nil && *req.Resolution == "", "request.resolution must not be empty"},
		{req.Quality != nil && *req.Quality == "", "request.quality must not be empty"},
		{req.Count != nil && *req.Count < 1, "request.count must be at least 1"},
		{req.Seed != nil && *req.Seed > maxImageSeed, fmt.Sprintf("request.seed must be from 0 to %d", uint64(maxImageSeed))},
		{req.Background != nil && !req.Background.IsValid(), "request.background must be opaque or transparent"},
		{req.OutputFormat != nil && !req.OutputFormat.IsValid(), "request.output_format must be png, jpeg or webp"},
	} {
		if check.refused {
			return NewConfigurationError(check.message)
		}
	}
	if err := checkImageFields(kind, req); err != nil {
		return err
	}
	for _, image := range req.Images {
		if err := checkImageSource(kind, image); err != nil {
			return err
		}
	}
	return nil
}

// checkImageFields refuses a field the provider does not have.
func checkImageFields(kind ProviderKind, req ImageRequest) error {
	switch kind {
	case ProviderKindOpenAI, ProviderKindOpenAICompatible:
		return refuseImageRequestFields(
			imageRequestField{"aspect_ratio", req.AspectRatio != nil},
			imageRequestField{"resolution", req.Resolution != nil},
			imageRequestField{"seed", req.Seed != nil && kind == ProviderKindOpenAI},
		)
	case ProviderKindOpenRouter:
		return nil
	case ProviderKindGemini:
		if err := refuseImageRequestFields(
			imageRequestField{"size", req.Size != nil},
			imageRequestField{"quality", req.Quality != nil},
			imageRequestField{"count above 1", req.Count != nil && *req.Count > 1},
			imageRequestField{"seed", req.Seed != nil},
		); err != nil {
			return err
		}
		if req.OutputFormat != nil && *req.OutputFormat == ImageFormatWebP {
			return NewConfigurationError("gemini makes no webp")
		}
		return nil
	case ProviderKindAnthropic, ProviderKindSystemOne:
	}
	return NewConfigurationError("this provider makes no images")
}

// imageRequestField is one optional field of an ImageRequest and whether the request sets it.
type imageRequestField struct {
	name string
	set  bool
}

// refuseImageRequestFields refuses the first field the request sets, which the provider has no field
// for.
func refuseImageRequestFields(fields ...imageRequestField) error {
	for _, field := range fields {
		if field.set {
			return NewConfigurationError("this provider has no field for request." + field.name)
		}
	}
	return nil
}

func checkImageSource(kind ProviderKind, image MediaSource) error {
	switch source := image.(type) {
	case URLSource:
		if kind == ProviderKindOpenAICompatible {
			return errImageByURL()
		}
		if strings.TrimSpace(source.URL) == "" {
			return NewConfigurationError("the url of an image must not be empty")
		}
		return nil
	case Base64Source:
		if err := checkImageType(source.MediaType); err != nil {
			return err
		}
		if _, ok := decodeBase64(source.Data); !ok {
			return NewConfigurationError("the data of an image must be base64 and not empty")
		}
		return nil
	}
	return NewConfigurationError("request.images must hold a Base64Source or a URLSource")
}

func errImageByURL() error {
	return NewConfigurationError("this provider takes an image only as base64 data, not by URL")
}

// imageFields is the fields of OpenAI's dialect, in the order a form has them.
func imageFields(req ImageRequest) []imageField {
	fields := []imageField{{"model", req.Model}, {"prompt", req.Prompt}}
	if req.Size != nil {
		fields = append(fields, imageField{"size", fmt.Sprintf("%dx%d", req.Size.Width, req.Size.Height)})
	}
	if req.Quality != nil {
		fields = append(fields, imageField{"quality", *req.Quality})
	}
	if req.Background != nil {
		fields = append(fields, imageField{"background", string(*req.Background)})
	}
	if req.OutputFormat != nil {
		fields = append(fields, imageField{"output_format", string(*req.OutputFormat)})
	}
	if req.Count != nil {
		fields = append(fields, imageField{"n", *req.Count})
	}
	if req.Seed != nil {
		fields = append(fields, imageField{"seed", *req.Seed})
	}
	return fields
}

type imageField struct {
	name  string
	value any
}

func imageObject(fields []imageField) map[string]any {
	body := make(map[string]any, len(fields))
	for _, field := range fields {
		body[field.name] = field.value
	}
	return body
}

// compatImageBody is the body for another server of OpenAI's dialect: JSON, or a form when it holds images.
// responseFormat asks the server for the image instead of its URL; Azure's models refuse the field.
func compatImageBody(req ImageRequest, responseFormat bool) (callBody, error) {
	fields := imageFields(req)
	if responseFormat {
		fields = append(fields, imageField{"response_format", "b64_json"})
	}
	if len(req.Images) == 0 {
		return jsonCallBody(imageObject(fields), req.ProviderOptions)
	}
	name := "image[]"
	if len(req.Images) == 1 {
		name = "image"
	}
	var files []formFile
	for _, image := range req.Images {
		source, ok := image.(Base64Source)
		if !ok {
			return callBody{}, errImageByURL()
		}
		data, ok := decodeBase64(source.Data)
		if !ok {
			return callBody{}, NewConfigurationError("the data of an image must be base64 and not empty")
		}
		filename := strings.Replace(strings.ToLower(source.MediaType), "/", ".", 1)
		files = append(files, formFile{name, filename, source.MediaType, data})
	}
	var texts []formField
	for _, field := range fields {
		texts = append(texts, formField{field.name, fmt.Sprint(field.value)})
	}
	return formCallBody(texts, files, req.ProviderOptions)
}

// openAIImageBody is the body for OpenAI's own API; with images it goes to images/edits.
func openAIImageBody(req ImageRequest) (callBody, error) {
	body := imageObject(imageFields(req))
	var images []any
	for _, image := range req.Images {
		address, err := mediaURL(image)
		if err != nil {
			return callBody{}, err
		}
		images = append(images, map[string]any{"image_url": address})
	}
	if len(images) > 0 {
		body["images"] = images
	}
	return jsonCallBody(body, req.ProviderOptions)
}

// openRouterImageBody is the body of OpenRouter; preferences is its provider object.
func openRouterImageBody(req ImageRequest, preferences any) (callBody, error) {
	body := imageObject(imageFields(req))
	if req.AspectRatio != nil {
		body["aspect_ratio"] = *req.AspectRatio
	}
	if req.Resolution != nil {
		body["resolution"] = *req.Resolution
	}
	var references []any
	for _, image := range req.Images {
		address, err := mediaURL(image)
		if err != nil {
			return callBody{}, err
		}
		references = append(references, map[string]any{"type": "image_url", "image_url": map[string]any{"url": address}})
	}
	if len(references) > 0 {
		body["input_references"] = references
	}
	if preferences != nil {
		body["provider"] = preferences
	}
	return jsonCallBody(body, req.ProviderOptions)
}

func geminiImageBody(req ImageRequest) (callBody, error) {
	parts := []any{map[string]any{"text": req.Prompt}}
	for _, image := range req.Images {
		part, err := geminiMediaPart(image, "")
		if err != nil {
			return callBody{}, err
		}
		parts = append(parts, part)
	}
	imageConfig := map[string]any{}
	if req.AspectRatio != nil {
		imageConfig["aspectRatio"] = *req.AspectRatio
	}
	if req.Resolution != nil {
		imageConfig["imageSize"] = *req.Resolution
	}
	if req.Background != nil {
		imageConfig["background"] = strings.ToUpper(string(*req.Background))
	}
	// With TEXT beside it, a model that makes no image answers with a sentence and STOP.
	config := map[string]any{"responseModalities": []string{"IMAGE"}}
	if len(imageConfig) > 0 {
		config["imageConfig"] = imageConfig
	}
	if req.OutputFormat != nil {
		mimeType := "IMAGE_" + strings.ToUpper(string(*req.OutputFormat))
		config["responseFormat"] = map[string]any{"image": map[string]any{"mimeType": mimeType}}
	}
	return jsonCallBody(map[string]any{
		"contents":         []any{map[string]any{"role": "user", "parts": parts}},
		"generationConfig": config,
	}, req.ProviderOptions)
}

// parseOpenAIImages reads an answer of OpenAI's dialect.
func parseOpenAIImages(kind ProviderKind, raw []byte, model string) (*ImageResponse, error) {
	answer, err := readAnswer(raw, "image")
	if err != nil {
		return nil, err
	}
	if err := refuseOpenAIDialectError(kind, answer, model); err != nil {
		return nil, err
	}
	var stated *string
	if format, _ := jsonString(answer, "output_format"); ImageFormat(format).IsValid() {
		mediaType := "image/" + format
		stated = &mediaType
	}
	var images []GeneratedImage
	for _, entry := range jsonObjects(answer, "data") {
		mediaType := nonEmptyString(entry, "media_type")
		if mediaType == nil {
			mediaType = stated
		}
		image, err := readImage(entry, "b64_json", mediaType)
		if err != nil {
			return nil, err
		}
		images = append(images, image)
	}
	inputTokens, outputTokens := openAIImageTokens(answer)
	resp, err := imageResponse(images, inputTokens, outputTokens)
	if err != nil {
		return nil, err
	}
	resp.Model = nonEmptyString(answer, "model")
	if kind == ProviderKindOpenRouter {
		if resp.UpstreamRoute, err = parseOpenRouterRoute(answer); err != nil {
			return nil, err
		}
	}
	return resp, nil
}

func parseGeminiImages(raw []byte, model string) (*ImageResponse, error) {
	answer, err := readGeminiAnswer(raw, "image", model)
	if err != nil {
		return nil, err
	}
	candidate, err := finishedGeminiCandidate(answer, "image")
	if err != nil {
		return nil, err
	}
	var images []GeneratedImage
	content, _ := jsonMap(candidate, "content")
	for _, part := range jsonObjects(content, "parts") {
		file, ok := jsonMap(part, "inlineData")
		// A thought is a draft.
		if thought, _ := part["thought"].(bool); thought || !ok {
			continue
		}
		image, err := readImage(file, "data", nonEmptyString(file, "mimeType"))
		if err != nil {
			return nil, err
		}
		images = append(images, image)
	}
	inputTokens, outputTokens := geminiTokenCounts(answer)
	resp, err := imageResponse(images, inputTokens, outputTokens)
	if err != nil {
		return nil, err
	}
	resp.Model = nonEmptyString(answer, "modelVersion")
	return resp, nil
}

// openAIImageTokens is the input and output tokens of an answer of OpenAI's dialect, nil when it reports none.
func openAIImageTokens(answer map[string]any) (inputTokens, outputTokens *uint64) {
	usage, _ := jsonMap(answer, "usage")
	count := func(name, other string) *uint64 {
		if tokens := tokenCountSum(usage, name); tokens != nil {
			return tokens
		}
		return tokenCountSum(usage, other)
	}
	return count("input_tokens", "prompt_tokens"), count("output_tokens", "completion_tokens")
}

// readOpenAIImageUsage is openAIImageTokens as an event and a limiter get them.
func readOpenAIImageUsage(answer map[string]any) *TokenUsage {
	return countedTokens(openAIImageTokens(answer))
}

func imageResponse(images []GeneratedImage, inputTokens, outputTokens *uint64) (*ImageResponse, error) {
	if len(images) == 0 {
		return nil, NewParseError("the answer has no image")
	}
	resp := &ImageResponse{Images: images}
	if inputTokens != nil || outputTokens != nil {
		resp.Usage = &ImageUsage{InputTokens: inputTokens, OutputTokens: outputTokens}
	}
	return resp, nil
}

// readImage reads an image of the type the provider states, or else of the type its first bytes show.
func readImage(entry map[string]any, key string, stated *string) (GeneratedImage, error) {
	text, _ := jsonString(entry, key)
	data, ok := decodeBase64(text)
	if !ok {
		return GeneratedImage{}, NewParseError("an image of the answer is missing, empty or not base64")
	}
	if stated != nil {
		return GeneratedImage{MediaType: *stated, Data: data}, nil
	}
	mediaType := sniffImage(data)
	if mediaType == "" {
		return GeneratedImage{}, NewParseError("the answer does not say what type an image is")
	}
	return GeneratedImage{MediaType: mediaType, Data: data}, nil
}

// sniffImage knows the image type patterns of the WHATWG MIME Sniffing Standard, for the formats a request can
// name; empty for any other data.
func sniffImage(data []byte) string {
	switch {
	case bytes.HasPrefix(data, []byte("\x89PNG\r\n\x1a\n")):
		return "image/png"
	case bytes.HasPrefix(data, []byte("\xff\xd8\xff")):
		return "image/jpeg"
	case bytes.HasPrefix(data, []byte("RIFF")) && len(data) >= 14 && string(data[8:14]) == "WEBPVP":
		return "image/webp"
	}
	return ""
}
