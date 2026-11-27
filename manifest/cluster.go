package manifest

import (
	"os"
	"sort"
	"strings"

	"github.com/ollama/ollama/types/model"
)

// This file holds helpers for ollama cluster (doctor, mv). It is kept apart
// from the upstream code so merges do not touch it.

// ManifestBlobDigestsForName returns the digests among
// ReferencedBlobDigestsForName(n) that are manifests: the named manifest
// itself and, for a manifest list, the manifest of every variant. Such a blob
// may be missing without harm: a manifest in the older manifests/ tree is not
// stored as a blob, and only the pulled variant of a list is on disk.
func ManifestBlobDigestsForName(n model.Name) (map[string]bool, error) {
	if !n.IsFullyQualified() {
		return nil, model.Unqualified(n)
	}
	p, root, err := resolveManifestPath(n)
	if err != nil {
		return nil, err
	}
	data, _, digest, err := readVerifiedManifest(p, root)
	if err != nil {
		return nil, err
	}

	out := map[string]bool{}
	add := func(d string) {
		if d == "" {
			return
		}
		if d, err := canonicalBlobDigest(d); err == nil {
			out[d] = true
		}
	}
	add(blobDigest(digest))

	m, err := parseManifest(data)
	if err != nil {
		return nil, err
	}
	if m.MediaType == MediaTypeManifestList {
		for i := range m.Manifests {
			add(m.Manifests[i].BlobDigest())
		}
	}
	return out, nil
}

// UnreferencedBlobs returns the digests of the files in the blobs directory
// that no manifest references, the blobs a prune would remove. Partial
// downloads are left out.
func UnreferencedBlobs() ([]string, error) {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()

	inUse, err := retainedBlobDigestsLocked()
	if err != nil {
		return nil, err
	}
	dir, err := BlobsPath("")
	if err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}

	var out []string
	for _, e := range entries {
		name := e.Name()
		if !strings.HasPrefix(name, "sha256-") || strings.Contains(name, "-partial") || strings.Contains(name, ".") {
			continue
		}
		d := NormalizeDigest(name)
		if ValidateDigest(d) != nil {
			continue
		}
		if _, ok := inUse[d]; !ok {
			out = append(out, d)
		}
	}
	sort.Strings(out)
	return out, nil
}
