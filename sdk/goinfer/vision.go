package goinfer

import (
	"errors"
	"fmt"
	"strings"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/multimodal"
)

// Images on goinfer: a Qwen3.5+ model whose configuration names its mmproj
// (Config.ProjFile) reads the images a request carries. The tower is loaded on
// the first image, on GOINFER_VISION_DEVICE (the GPU on a CUDA model), and
// resizes each image to at most GOINFER_VISION_MAX_PIXELS; each image becomes
// a Qwen image block in the prompt, and the turn generates through
// decoder.Model.GenerateQwenVLDeepstackSpans, which runs the tower only over
// images the resident KV does not already hold from an earlier turn of the
// conversation. Such a turn does not speculate: goinfer's image path has no
// draft.

// imageMarker is the text that stands for image i in the rendered prompt until
// its block replaces it: private-use runes no template or user text produces.
func imageMarker(i int) string { return fmt.Sprintf("goinfer-image-%d", i) }

// imageDocument replaces every image in d's messages (PrepareMediaDocument's
// []byte content, alone or among text parts) with its marker and returns the
// images in prompt order. Text parts keep their order and are joined verbatim.
func imageDocument(d model.D) (model.D, [][]byte, error) {
	msgs, ok := d["messages"].([]model.D)
	if !ok {
		return d, nil, nil
	}
	var images [][]byte
	out := make([]model.D, len(msgs))
	for i, msg := range msgs {
		out[i] = msg
		var b strings.Builder
		switch c := msg["content"].(type) {
		case []byte:
			b.WriteString(imageMarker(len(images)))
			images = append(images, c)
		case []any:
			for _, part := range c {
				switch p := part.(type) {
				case string:
					b.WriteString(p)
				case []byte:
					b.WriteString(imageMarker(len(images)))
					images = append(images, p)
				default:
					return nil, nil, fmt.Errorf("goinfer: message[%d]: content part of type %T: %w", i, part, errors.ErrUnsupported)
				}
			}
		default:
			continue
		}
		m := msg.ShallowClone()
		m["content"] = b.String()
		out[i] = m
	}
	doc := d.ShallowClone()
	doc["messages"] = out
	return doc, images, nil
}

// vlTurn is an image turn's input to GenerateQwenVLDeepstackSpans.
type vlTurn struct {
	spans      []decoder.ImageSpan
	grids      [][3]int
	merge      int
	imageToken int
	pixels     [][]float32
	vision     *multimodal.QwenVision
}

// features runs the tower over every image, in prompt order: the rows the
// decoder splices in for the image blocks.
func (v *vlTurn) features() ([]float32, [][]float32, error) {
	var all []float32
	for i := range v.pixels {
		f, err := v.vision.Features(v.pixels[i], v.grids[i])
		if err != nil {
			return nil, nil, fmt.Errorf("goinfer: image %d: vision tower: %w", i, err)
		}
		all = append(all, f...)
	}
	return all, nil, nil
}

// loadVision loads the mmproj's tower once.
func (b *Backend) loadVision() (*multimodal.QwenVision, error) {
	b.visionOnce.Do(func() {
		if b.projFile == "" {
			b.visionErr = fmt.Errorf("goinfer: this model has no vision projector configured (an mmproj): %w", errors.ErrUnsupported)
			return
		}
		b.vision, b.visionErr = multimodal.LoadQwenVisionMMProj(b.projFile, b.visionDev)
		if b.visionErr == nil && b.visionPx > 0 {
			b.visionErr = b.vision.SetMaxPixels(b.visionPx)
		}
	})
	return b.vision, b.visionErr
}

// imagePrompt replaces each image's marker in the rendered prompt with its
// Qwen image block, preprocessing the images, and returns the turn's image
// input; spans are filled in by place once the prompt is tokenized.
func (b *Backend) imagePrompt(prompt string, images [][]byte) (string, *vlTurn, error) {
	vision, err := b.loadVision()
	if err != nil {
		return "", nil, err
	}
	imageToken, ok := b.tok.TokenID(multimodal.QwenImagePad)
	if !ok {
		return "", nil, fmt.Errorf("goinfer: the tokenizer has no %s token: %w", multimodal.QwenImagePad, errors.ErrUnsupported)
	}
	v := &vlTurn{merge: vision.MergeSize(), imageToken: imageToken, vision: vision}
	for i, img := range images {
		marker := imageMarker(i)
		if strings.Count(prompt, marker) != 1 {
			return "", nil, fmt.Errorf("goinfer: image %d: the chat template rendered its place %d times, want once", i, strings.Count(prompt, marker))
		}
		pixels, grid, err := vision.Preprocess(img)
		if err != nil {
			return "", nil, fmt.Errorf("goinfer: image %d: %w", i, err)
		}
		n := multimodal.QwenMergedTokens(grid, v.merge)
		prompt = strings.Replace(prompt, marker, multimodal.QwenImageBlock(n), 1)
		v.pixels = append(v.pixels, pixels)
		v.grids = append(v.grids, grid)
		v.spans = append(v.spans, decoder.ImageSpan{Len: n, Hash: multimodal.HashImageBytes(img)})
	}
	return prompt, v, nil
}

// place finds each image block's placeholder run in the tokenized prompt and
// records where it starts; a run that is not the block's length is a template
// or tokenizer mismatch.
func (v *vlTurn) place(ids []int) error {
	runs := multimodal.FindImageRuns(ids, v.imageToken)
	if len(runs) != len(v.spans) {
		return fmt.Errorf("goinfer: the prompt has %d image placeholder runs for %d images", len(runs), len(v.spans))
	}
	for i, r := range runs {
		if r[1] != v.spans[i].Len {
			return fmt.Errorf("goinfer: image %d: a placeholder run of %d tokens, want %d", i, r[1], v.spans[i].Len)
		}
		v.spans[i].Pos = r[0]
	}
	return nil
}

// blocks is text with each image's marker replaced by its Qwen image block, as
// imagePrompt does to the prompt; text unchanged for a nil turn (no images).
// kvScope's renders of the conversation go through it, so they tokenize as the
// prompt does past an image.
func (v *vlTurn) blocks(text string) string {
	if v == nil {
		return text
	}
	for i, s := range v.spans {
		text = strings.ReplaceAll(text, imageMarker(i), multimodal.QwenImageBlock(s.Len))
	}
	return text
}
