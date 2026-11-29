package main

import (
	"os"

	"github.com/ardanlabs/kronk/cmd/kronk/cli"
)

func main() {
	os.Exit(cli.Main())
}
