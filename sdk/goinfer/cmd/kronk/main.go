// Command kronk is the kronk command with goinfer linked in: a model whose
// configuration sets backend: goinfer loads on goinfer, every other model on
// llama.cpp as before. Build it with -tags cuda for goinfer's GPU backend:
//
//	cd sdk/goinfer && CGO_ENABLED=0 go build -tags cuda -o kronk ./cmd/kronk
package main

import (
	"os"

	"github.com/ardanlabs/kronk/cmd/kronk/cli"
	_ "github.com/ardanlabs/kronk/sdk/goinfer"
)

func main() {
	os.Exit(cli.Main())
}
