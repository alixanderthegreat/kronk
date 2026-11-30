package goinfer

import (
	"github.com/townsendmerino/goinfer/multimodal"
	"strings"
	"testing"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestImageDocument_markersInOrder: every image becomes its marker where it stood, text parts keep their order, messages
// without media are untouched, and the images come back in prompt order.
func TestImageDocument_markersInOrder(t *testing.T) {
	a, b := []byte("image-a"), []byte("image-b")
	d := model.D{"messages": []model.D{
		{"role": "system", "content": "be brief"},
		{"role": "user", "content": []any{"look: ", a, " and ", b}},
		{"role": "user", "content": a},
	}}
	doc, images, err := imageDocument(d)
	if err != nil {
		t.Fatal(err)
	}
	msgs := doc["messages"].([]model.D)
	if got := msgs[0]["content"]; got != "be brief" {
		t.Errorf("a text message changed: %v", got)
	}
	if got, want := msgs[1]["content"], "look: "+imageMarker(0)+" and "+imageMarker(1); got != want {
		t.Errorf("mixed message: %q, want %q", got, want)
	}
	if got := msgs[2]["content"]; got != imageMarker(2) {
		t.Errorf("image-only message: %q", got)
	}
	if len(images) != 3 || string(images[0]) != "image-a" || string(images[1]) != "image-b" || string(images[2]) != "image-a" {
		t.Errorf("images %q, want a, b, a", images)
	}
	if _, still := d["messages"].([]model.D)[1]["content"].([]any); !still {
		t.Error("the request document was modified")
	}
	if strings.Contains(imageMarker(0), "<|") {
		t.Error("a marker looks like a special token")
	}
}

// TestVLTurnPlace: each image block's run is found in order and its start recorded; a missing run or one of the wrong length is
// an error, not a silent misplacement.
func TestVLTurnPlace(t *testing.T) {
	const pad = 9
	ids := []int{1, 2, 8, pad, pad, pad, 7, 3, 8, pad, pad, 7, 4}
	v := &vlTurn{imageToken: pad, spans: []decoder.ImageSpan{{Len: 3}, {Len: 2}}}
	if err := v.place(ids); err != nil {
		t.Fatal(err)
	}
	if v.spans[0].Pos != 3 || v.spans[1].Pos != 9 {
		t.Errorf("spans at %d and %d, want 3 and 9", v.spans[0].Pos, v.spans[1].Pos)
	}
	if err := (&vlTurn{imageToken: pad, spans: []decoder.ImageSpan{{Len: 4}, {Len: 2}}}).place(ids); err == nil {
		t.Error("a run of the wrong length was accepted")
	}
	if err := (&vlTurn{imageToken: pad, spans: []decoder.ImageSpan{{Len: 3}}}).place(ids); err == nil {
		t.Error("an extra run was accepted")
	}
}

// An image turn's chunks carry the media object, as the llama.cpp backend's
// media path marks them, so a client can tell its images were seen; a text
// turn's carry the text object.
func TestRequestObject_mediaForAnImageTurn(t *testing.T) {
	if got := (request{vl: &vlTurn{}}).object(); got != model.ObjectChatMedia {
		t.Errorf("an image turn's object is %q, want %q", got, model.ObjectChatMedia)
	}
	if got := (request{}).object(); got != model.ObjectChatText {
		t.Errorf("a text turn's object is %q, want %q", got, model.ObjectChatText)
	}
}

// blocks puts each image's block where its marker is, as the prompt has it, and
// leaves a text turn's renders alone.
func TestVLTurnBlocks(t *testing.T) {
	v := &vlTurn{spans: []decoder.ImageSpan{{Len: 3}, {Len: 1}}}
	got := v.blocks("a" + imageMarker(0) + "b" + imageMarker(1) + "c")
	want := "a" + multimodal.QwenImageBlock(3) + "b" + multimodal.QwenImageBlock(1) + "c"
	if got != want {
		t.Errorf("blocks = %q, want %q", got, want)
	}
	var none *vlTurn
	if got := none.blocks("a" + imageMarker(0)); got != "a"+imageMarker(0) {
		t.Errorf("a nil turn changed its text: %q", got)
	}
}
