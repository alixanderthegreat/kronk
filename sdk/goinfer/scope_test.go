package goinfer

import "testing"

func TestKeepOf(t *testing.T) {
	tests := []struct {
		name      string
		ids, nids []int
		want      int
	}{
		{"the next turn rewrites the generation tail", []int{1, 2, 3, 9, 9}, []int{1, 2, 3, 7, 7, 7}, 3},
		{"the next turn keeps the whole prompt", []int{1, 2, 3, 4}, []int{1, 2, 3, 4, 5, 6}, 3},
		{"nothing shared", []int{1, 2}, []int{3, 4}, 0},
		{"an empty prompt", nil, []int{1}, 0},
	}
	for _, tt := range tests {
		if got := keepOf(tt.ids, tt.nids); got != tt.want {
			t.Errorf("%s: keepOf = %d, want %d", tt.name, got, tt.want)
		}
	}
}
