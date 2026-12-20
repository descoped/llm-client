package llmclient

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"fmt"
)

// callBody is the body of a call that may upload files, with its media type (spec §7.3, §7.4).
type callBody struct {
	contentType string
	content     []byte
}

// jsonCallBody is the JSON body with the provider options in it.
func jsonCallBody(body, options map[string]any) (callBody, error) {
	body, err := withProviderOptions(body, options)
	if err != nil {
		return callBody{}, err
	}
	content, err := marshalJSONNoEscape(body)
	if err != nil {
		return callBody{}, NewInternalError(fmt.Sprintf("marshal request: %v", err))
	}
	return callBody{contentType: "application/json", content: content}, nil
}

// formFile is one file of a multipart/form-data body.
type formFile struct {
	name, filename, mediaType string
	bytes                     []byte
}

// formCallBody is a multipart/form-data body (RFC 7578): the text parts, then the provider options, then the files.
func formCallBody(fields []formField, files []formFile, options map[string]any) (callBody, error) {
	var taken []string
	size := 1024
	for _, field := range fields {
		taken = append(taken, field.name)
	}
	for _, file := range files {
		taken = append(taken, file.name)
		size += len(file.bytes) + 256
	}
	more, err := providerOptionParts(options, taken)
	if err != nil {
		return callBody{}, err
	}
	random := make([]byte, 32)
	if _, err := rand.Read(random); err != nil {
		return callBody{}, NewInternalError(fmt.Sprintf("random boundary: %v", err))
	}
	boundary := hex.EncodeToString(random)
	var form bytes.Buffer
	form.Grow(size)
	for _, parts := range [][]formField{fields, more} {
		for _, part := range parts {
			fmt.Fprintf(&form, "--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n",
				boundary, part.name, part.value)
		}
	}
	for _, file := range files {
		fmt.Fprintf(&form,
			"--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n",
			boundary, file.name, file.filename, file.mediaType)
		form.Write(file.bytes)
		form.WriteString("\r\n")
	}
	fmt.Fprintf(&form, "--%s--\r\n", boundary)
	return callBody{contentType: "multipart/form-data; boundary=" + boundary, content: form.Bytes()}, nil
}
