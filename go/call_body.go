package llmclient

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"fmt"
)

// callBody is the body of a call that may upload files, with its media type (spec §7.3, §7.4). It is
// assembled before the first attempt, with the provider options in it, and encoded at each attempt
// (spec §6.2.1); every attempt of a call sends the same bytes.
type callBody struct {
	contentType string
	// json is the body of a JSON call; nil for a form.
	json map[string]any
	// form is the body of a multipart/form-data call; nil for JSON.
	form *formBody
}

// encode writes the body for one attempt.
func (b callBody) encode() ([]byte, error) {
	if b.form != nil {
		return b.form.encode(), nil
	}
	return attemptBody(b.json, "request")
}

// jsonCallBody is the JSON body with the provider options in it.
func jsonCallBody(body, options map[string]any) (callBody, error) {
	body, err := withProviderOptions(body, options)
	if err != nil {
		return callBody{}, err
	}
	return callBody{contentType: "application/json", json: body}, nil
}

// formFile is one file of a multipart/form-data body.
type formFile struct {
	name, filename, mediaType string
	bytes                     []byte
}

// formBody is a multipart/form-data body (RFC 7578): its text parts, the provider options among them, its
// files, and the boundary chosen once for the call.
type formBody struct {
	boundary string
	parts    []formField
	files    []formFile
}

// formCallBody is a multipart/form-data body: the text parts, then the provider options, then the files.
func formCallBody(fields []formField, files []formFile, options map[string]any) (callBody, error) {
	var taken []string
	for _, field := range fields {
		taken = append(taken, field.name)
	}
	for _, file := range files {
		taken = append(taken, file.name)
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
	form := &formBody{boundary: boundary, parts: append(append([]formField(nil), fields...), more...), files: files}
	return callBody{contentType: "multipart/form-data; boundary=" + boundary, form: form}, nil
}

// encode writes the form's framing, its parts and its files.
func (f *formBody) encode() []byte {
	size := 1024
	for _, file := range f.files {
		size += len(file.bytes) + 256
	}
	var form bytes.Buffer
	form.Grow(size)
	for _, part := range f.parts {
		fmt.Fprintf(&form, "--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n",
			f.boundary, part.name, part.value)
	}
	for _, file := range f.files {
		fmt.Fprintf(&form,
			"--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\nContent-Type: %s\r\n\r\n",
			f.boundary, file.name, file.filename, file.mediaType)
		form.Write(file.bytes)
		form.WriteString("\r\n")
	}
	fmt.Fprintf(&form, "--%s--\r\n", f.boundary)
	return form.Bytes()
}
