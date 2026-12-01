package goinfer

import (
	"slices"
	"strconv"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/decoder"
)

// turnProbe is the content of the probe turns kvScope renders: text no
// template starts a marker with, so two renders part ways at the probe and
// never inside a marker.
const turnProbe = "\x00kronk turn probe\x00"

// kvScope tells goinfer where this prompt's next turn will part from it, so a
// model with recurrent layers keeps its state there and the next request
// continues from it rather than reading the whole conversation again (the
// attention layers' KV is reusable at any position; recurrent state only
// where it was saved). Each position is found from the chat template itself,
// as goinfer's own server finds it: the conversation rendered again in the
// shape of the change, and the point where the two renders part, counted in
// tokens of ids, the prompt's own.
//
//   - Keep: the prompt less its generation tail, which the next turn's
//     history render rewrites: the conversation followed by a reply and a
//     user message.
//   - MsgBoundary: the prompt before its last message's content, for a next
//     request that rewrites the last message.
//   - Boundary: the system-and-tools prefix before the first conversation
//     message, shared by every conversation with the same instructions.
//   - ReadOnly: the request's cache_read_only, a client's side request (a
//     next-message suggestion) that reads the conversation's cache and must
//     leave it as the next turn expects to find it.
//
// A position the renders can't establish is 0, which only costs reuse. On an
// image turn (vl) each render's image markers become the image blocks the
// prompt has, so the renders count in the prompt's own tokens past an image.
func (b *Backend) kvScope(d model.D, ids []int, vl *vlTurn) decoder.KVScope {
	msgs, _ := d["messages"].([]model.D)
	if len(msgs) == 0 {
		return decoder.KVScope{}
	}

	sc := decoder.KVScope{ReadOnly: cacheReadOnly(d)}

	next := append(slices.Clone(msgs),
		model.D{"role": model.RoleAssistant, "content": turnProbe},
		model.D{"role": model.RoleUser, "content": turnProbe})
	if nids, ok := b.renderIDs(d, next, vl); ok {
		sc.Keep = keepOf(ids, nids)
	}

	first := slices.IndexFunc(msgs, func(m model.D) bool { return m["role"] != "system" })
	if first >= 0 {
		sc.Boundary = b.boundaryBefore(d, msgs, first, ids, vl)
	}
	if last := len(msgs) - 1; first >= 0 && last > first {
		sc.MsgBoundary = b.boundaryBefore(d, msgs, last, ids, vl)
	}

	return sc
}

// cacheReadOnly reports the request's cache_read_only, as the llama.cpp
// backend reads it: true, or a string strconv.ParseBool takes as true.
func cacheReadOnly(d model.D) bool {
	switch v := d["cache_read_only"].(type) {
	case bool:
		return v
	case string:
		b, err := strconv.ParseBool(v)
		return err == nil && b
	}
	return false
}

// keepOf is Keep for a prompt of ids whose next turn renders as nids: the
// tokens the two share. When the next turn keeps the whole prompt, as a
// thinking template does (its generation tail, "<think>\n", is where the reply
// it renders back starts), everything but the last token is kept: the pass
// that reads the last token gives this turn its logits, and goinfer saves
// recurrent state only before a prompt's final pass.
func keepOf(ids, nids []int) int {
	k := commonPrefix(ids, nids)
	if k == len(ids) {
		return max(k-1, 0)
	}
	return k
}

// boundaryBefore is how many leading tokens of ids come before message i's
// content: the two renders, with i's content as it is and changed at its
// start, agree up to there. 0 when they don't establish it.
func (b *Backend) boundaryBefore(d model.D, msgs []model.D, i int, ids []int, vl *vlTurn) int {
	content, ok := msgs[i]["content"].(string)
	if !ok {
		return 0
	}

	changed := slices.Clone(msgs)
	changed[i] = msgs[i].ShallowClone()
	changed[i]["content"] = "\x01" + content

	a, err := b.renderPrompt(withMessages(d, msgs))
	if err != nil {
		return 0
	}
	c, err := b.renderPrompt(withMessages(d, changed))
	if err != nil {
		return 0
	}

	k := commonPrefix([]byte(a), []byte(c))
	if k == 0 || k == len(a) {
		return 0
	}
	pre, err := b.tok.Encode(vl.blocks(a[:k]), b.addBOS)
	if err != nil || len(pre) == 0 || len(pre) >= len(ids) || !slices.Equal(pre, ids[:len(pre)]) {
		return 0
	}

	return len(pre)
}

// renderIDs renders d with msgs in place of its messages, with an image turn's
// blocks in place of its markers, and tokenizes it.
func (b *Backend) renderIDs(d model.D, msgs []model.D, vl *vlTurn) ([]int, bool) {
	text, err := b.renderPrompt(withMessages(d, msgs))
	if err != nil {
		return nil, false
	}
	ids, err := b.tok.Encode(vl.blocks(text), b.addBOS)
	if err != nil {
		return nil, false
	}
	return ids, true
}

func withMessages(d model.D, msgs []model.D) model.D {
	r := d.ShallowClone()
	r["messages"] = msgs
	return r
}

func commonPrefix[T comparable](a, b []T) int {
	n := min(len(a), len(b))
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}
