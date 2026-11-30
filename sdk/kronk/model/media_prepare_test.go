package model

import (
	"bytes"
	"encoding/base64"
	"testing"
)

// pngHeader is enough of a PNG for the media detector: the magic bytes.
var pngHeader = []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")

// TestPrepareMediaDocument_keepsImages: an OpenAI-format message with text and an image keeps both, in order, as a []any of the
// text and the image's bytes; a text-only request is PrepareTextDocument's and reports no media.
func TestPrepareMediaDocument_keepsImages(t *testing.T) {
	url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(pngHeader)
	d := D{"messages": []D{{
		"role": "user",
		"content": []D{
			{"type": "text", "text": "what is this?"},
			{"type": "image_url", "image_url": D{"url": url}},
		},
	}}}
	doc, hasMedia, err := PrepareMediaDocument(d, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !hasMedia {
		t.Fatal("an image_url part was not reported as media")
	}
	parts, ok := doc["messages"].([]D)[0]["content"].([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("content is %T %v, want two parts", doc["messages"].([]D)[0]["content"], doc["messages"].([]D)[0]["content"])
	}
	if s, _ := parts[0].(string); s != "what is this?" {
		t.Errorf("part 0 is %v, want the text", parts[0])
	}
	if b, _ := parts[1].([]byte); !bytes.Equal(b, pngHeader) {
		t.Errorf("part 1 is %T, want the image's bytes", parts[1])
	}
	if _, isParts := d["messages"].([]D)[0]["content"].([]D); !isParts {
		t.Error("the request document was modified")
	}

	_, hasMedia, err = PrepareMediaDocument(D{"messages": []D{{"role": "user", "content": "hi"}}}, nil)
	if err != nil || hasMedia {
		t.Errorf("a text request: hasMedia %v, err %v", hasMedia, err)
	}
}
