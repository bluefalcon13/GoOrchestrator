package tasks

import (
	"bytes"
	"context"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/scanner"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"go-orchestrator/llm"
)

var forbiddenImportSubstrings = []string{
	"your_project",
	"your-project",
	"your_module",
	"your-module",
	"your_project_name",
	"example.com/placeholder",
}

var braceNewlineRE = regexp.MustCompile(`(\)|\belse\b|\bstruct\b|\binterface\b)[ \t]*(?://[^\r\n]*)?\r?\n[ \t]*\{`)

// RepairGoArtifacts runs a 0ms best-effort syntax repair on generated .go
// artifacts for Gemma 4's brace-on-newline quirk (`func Foo()\n{`) and formats
// valid Go files with go/format before running CheckGoArtifacts.
func RepairGoArtifacts(artifacts map[string]string) {
	fset := token.NewFileSet()
	for path, content := range artifacts {
		if !strings.HasSuffix(strings.ToLower(path), ".go") {
			continue
		}
		if strings.ContainsRune(content, '\x00') {
			continue
		}
		_, err := parser.ParseFile(fset, path, content, parser.AllErrors)
		if err != nil && strings.Contains(err.Error(), "unexpected semicolon or newline before {") {
			repaired := braceNewlineRE.ReplaceAllString(content, "$1 {")
			if _, err2 := parser.ParseFile(fset, path, repaired, parser.AllErrors); err2 == nil {
				content = repaired
				err = nil
			}
		}
		if err == nil {
			content = repairGoImports(fset, path, content)
			if formatted, fmtErr := format.Source([]byte(content)); fmtErr == nil {
				artifacts[path] = string(formatted)
			} else {
				artifacts[path] = content
			}
		}
	}
}

var commonStdlibImports = map[string]string{
	"atomic":   "sync/atomic",
	"bytes":    "bytes",
	"context":  "context",
	"errors":   "errors",
	"filepath": "path/filepath",
	"flag":     "flag",
	"fmt":      "fmt",
	"http":     "net/http",
	"httptest": "net/http/httptest",
	"io":       "io",
	"json":     "encoding/json",
	"os":       "os",
	"regexp":   "regexp",
	"sort":     "sort",
	"strconv":  "strconv",
	"strings":  "strings",
	"sync":     "sync",
	"testing":  "testing",
	"time":     "time",
}

func importLocalName(imp *ast.ImportSpec) (localName, importPath string) {
	importPath, _ = strconv.Unquote(imp.Path.Value)
	if imp.Name != nil {
		return imp.Name.Name, importPath
	}
	if idx := strings.LastIndex(importPath, "/"); idx >= 0 {
		return importPath[idx+1:], importPath
	}
	return importPath, importPath
}

// repairGoImports removes unused imports and injects missing common stdlib
// imports in 0ms using go/ast + go/format.
func repairGoImports(fset *token.FileSet, path, content string) string {
	f, err := parser.ParseFile(fset, path, content, parser.ParseComments)
	if err != nil {
		return content
	}

	selectorNames := make(map[string]bool)
	unresolvedSelectors := make(map[string]bool)
	ast.Inspect(f, func(n ast.Node) bool {
		sel, ok := n.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if ident, ok := sel.X.(*ast.Ident); ok {
			selectorNames[ident.Name] = true
			if ident.Obj == nil {
				unresolvedSelectors[ident.Name] = true
			}
		}
		return true
	})

	importedLocals := make(map[string]bool)
	importedPaths := make(map[string]bool)
	changed := false

	newDecls := make([]ast.Decl, 0, len(f.Decls))
	for _, decl := range f.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || gd.Tok != token.IMPORT {
			newDecls = append(newDecls, decl)
			continue
		}
		keptSpecs := make([]ast.Spec, 0, len(gd.Specs))
		for _, spec := range gd.Specs {
			imp, ok := spec.(*ast.ImportSpec)
			if !ok {
				keptSpecs = append(keptSpecs, spec)
				continue
			}
			local, impPath := importLocalName(imp)
			if local != "_" && local != "." && !selectorNames[local] {
				changed = true
				continue
			}
			importedLocals[local] = true
			importedPaths[impPath] = true
			keptSpecs = append(keptSpecs, imp)
		}
		if len(keptSpecs) > 0 {
			gd.Specs = keptSpecs
			newDecls = append(newDecls, gd)
		} else {
			changed = true
		}
	}
	if changed {
		f.Decls = newDecls
		var buf bytes.Buffer
		if err := format.Node(&buf, fset, f); err == nil {
			content = buf.String()
		}
	}

	var missing []string
	for local := range unresolvedSelectors {
		if importedLocals[local] {
			continue
		}
		if stdPath, ok := commonStdlibImports[local]; ok && !importedPaths[stdPath] {
			missing = append(missing, stdPath)
		}
	}
	if len(missing) == 0 {
		return content
	}
	sort.Strings(missing)
	var impLines strings.Builder
	for _, p := range missing {
		impLines.WriteString("\nimport ")
		impLines.WriteString(strconv.Quote(p))
		impLines.WriteByte('\n')
	}
	// Insert right after the package declaration line.
	if pkgEnd := strings.IndexByte(content, '\n'); pkgEnd >= 0 {
		return content[:pkgEnd+1] + impLines.String() + content[pkgEnd+1:]
	}
	return content
}

// CheckGoArtifacts runs a 0ms Go AST parse + placeholder-import check on
// generated .go artifacts before invoking the 26B Reviewer.
func CheckGoArtifacts(artifacts map[string]string, modulePath string) []string {
	var defects []string
	fset := token.NewFileSet()
	if strings.TrimSpace(modulePath) == "" {
		modulePath = "app"
	}

	for path, content := range artifacts {
		if !strings.HasSuffix(strings.ToLower(path), ".go") {
			continue
		}
		if strings.ContainsRune(content, '\x00') {
			defects = append(defects, fmt.Sprintf("%s: contains null bytes (\\x00) from generation corruption", path))
			continue
		}
		f, err := parser.ParseFile(fset, path, content, parser.AllErrors)
		if err != nil {
			snippet := ""
			if errList, ok := err.(scanner.ErrorList); ok && len(errList) > 0 {
				lineNo := errList[0].Pos.Line
				lines := strings.Split(content, "\n")
				if lineNo >= 1 && lineNo <= len(lines) {
					snippet = fmt.Sprintf(" (near line %d: %q)", lineNo, strings.TrimSpace(lines[lineNo-1]))
				}
			}
			defects = append(defects, fmt.Sprintf("%s: Go syntax/truncation error: %v%s", path, err, snippet))
			continue
		}
		for _, imp := range f.Imports {
			impPath := strings.Trim(imp.Path.Value, `"`)
			lower := strings.ToLower(impPath)
			bad := strings.HasPrefix(lower, "project/")
			if !bad {
				for _, sub := range forbiddenImportSubstrings {
					if strings.Contains(lower, sub) {
						bad = true
						break
					}
				}
			}
			if bad {
				defects = append(defects, fmt.Sprintf("%s: forbidden placeholder import %q; use module path %q", path, impPath, modulePath))
			}
		}
	}

	return defects
}

var goFileRefRE = regexp.MustCompile(`\b[a-zA-Z0-9_/-]+\.go\b`)

// ExtractGoExports runs a 0ms Go AST scan over generated .go artifacts to
// extract exported type, function, method, const, and var names per file.
func ExtractGoExports(artifacts map[string]string) map[string][]string {
	exports := make(map[string][]string)
	fset := token.NewFileSet()

	for path, content := range artifacts {
		if !strings.HasSuffix(strings.ToLower(path), ".go") {
			continue
		}
		f, err := parser.ParseFile(fset, path, content, 0)
		if err != nil {
			continue
		}
		seen := make(map[string]bool)
		var syms []string
		addSym := func(s string) {
			if s != "" && !seen[s] {
				seen[s] = true
				syms = append(syms, s)
			}
		}

		for _, decl := range f.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				if d.Name == nil || !ast.IsExported(d.Name.Name) {
					continue
				}
				if d.Recv != nil && len(d.Recv.List) > 0 {
					recvName := receiverTypeName(d.Recv.List[0].Type)
					if recvName != "" {
						addSym(recvName + "." + d.Name.Name)
						continue
					}
				}
				addSym(d.Name.Name)
			case *ast.GenDecl:
				for _, spec := range d.Specs {
					switch s := spec.(type) {
					case *ast.TypeSpec:
						if s.Name != nil && ast.IsExported(s.Name.Name) {
							addSym(s.Name.Name)
						}
					case *ast.ValueSpec:
						for _, ident := range s.Names {
							if ident != nil && ast.IsExported(ident.Name) {
								addSym(ident.Name)
							}
						}
					}
				}
			}
		}
		sort.Strings(syms)
		exports[path] = syms
	}

	return exports
}

func receiverTypeName(expr ast.Expr) string {
	switch t := expr.(type) {
	case *ast.Ident:
		return t.Name
	case *ast.StarExpr:
		if id, ok := t.X.(*ast.Ident); ok {
			return id.Name
		}
	}
	return ""
}

// HasContractDrift performs a 0ms check comparing Epic N's actual Go files and
// exports against Epic N+1's assumptions. Returns (false, "") when zero drift
// is detected so the LLM delta reconcile pass can be skipped completely.
func HasContractDrift(epicExports map[string][]string, epicFiles []string, nextEpic llm.EpicSpec, _ llm.ProjectContract) (bool, string) {
	if len(epicFiles) > 0 && len(epicExports) == 0 {
		return true, "previous epic produced no parseable Go exports"
	}

	producedPaths := make(map[string]bool, len(epicFiles)*2)
	for _, f := range epicFiles {
		norm := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(f)), "./")
		producedPaths[norm] = true
		producedPaths[filepath.Base(norm)] = true
	}

	nextOwnFiles := make(map[string]bool)
	for _, st := range nextEpic.Stories {
		for _, t := range st.Tasks {
			for _, tf := range t.TargetFiles {
				norm := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(tf)), "./")
				nextOwnFiles[norm] = true
				nextOwnFiles[filepath.Base(norm)] = true
			}
		}
	}

	for _, st := range nextEpic.Stories {
		for _, t := range st.Tasks {
			for _, ref := range goFileRefRE.FindAllString(t.Description, -1) {
				normRef := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(ref)), "./")
				baseRef := filepath.Base(normRef)
				if nextOwnFiles[normRef] || nextOwnFiles[baseRef] {
					continue
				}
				if len(producedPaths) > 0 && !producedPaths[normRef] && !producedPaths[baseRef] {
					return true, fmt.Sprintf("next epic references %q which was not produced by previous epic", ref)
				}
			}
		}
	}

	return false, ""
}

// CheckPackageDuplicateDecls runs a 0ms Go AST scan across cumulative .go
// artifacts grouped by package directory to catch cross-file symbol
// redeclarations (e.g., two tasks in the same package declaring `type Limiter`).
func CheckPackageDuplicateDecls(allArtifacts map[string]string) []string {
	type declOrigin struct {
		file string
	}
	fset := token.NewFileSet()
	// dir -> symbol -> origin file
	seenByDir := make(map[string]map[string]declOrigin)
	var paths []string
	for p := range allArtifacts {
		if strings.HasSuffix(strings.ToLower(p), ".go") {
			paths = append(paths, p)
		}
	}
	sort.Strings(paths)

	var defects []string
	for _, path := range paths {
		f, err := parser.ParseFile(fset, path, allArtifacts[path], 0)
		if err != nil {
			continue
		}
		norm := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(path)), "./")
		dir := filepath.Dir(norm)
		if seenByDir[dir] == nil {
			seenByDir[dir] = make(map[string]declOrigin)
		}
		record := func(sym string) {
			if sym == "" || sym == "_" {
				return
			}
			if prev, exists := seenByDir[dir][sym]; exists && prev.file != norm {
				defects = append(defects, fmt.Sprintf("%s: %s redeclared in package dir %q (already declared in %s)", norm, sym, dir, prev.file))
				return
			}
			seenByDir[dir][sym] = declOrigin{file: norm}
		}

		for _, decl := range f.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				if d.Name == nil {
					continue
				}
				if d.Recv != nil && len(d.Recv.List) > 0 {
					if recv := receiverTypeName(d.Recv.List[0].Type); recv != "" {
						record(recv + "." + d.Name.Name)
					}
					continue
				}
				if d.Name.Name == "init" {
					continue
				}
				record(d.Name.Name)
			case *ast.GenDecl:
				for _, spec := range d.Specs {
					switch s := spec.(type) {
					case *ast.TypeSpec:
						if s.Name != nil {
							record(s.Name.Name)
						}
					case *ast.ValueSpec:
						for _, ident := range s.Names {
							if ident != nil {
								record(ident.Name)
							}
						}
					}
				}
			}
		}
	}
	return defects
}

// CheckGoPackageVet runs 0ms duplicate-declaration checks followed by an offline
// `go vet ./...` pass over cumulative artifacts in a scratch directory.
// Missing uncached third-party modules are tolerated so offline checks never
// stall on GOPROXY downloads while internal/stdlib type errors are caught.
func CheckGoPackageVet(allArtifacts map[string]string, modulePath string) []string {
	if defects := CheckPackageDuplicateDecls(allArtifacts); len(defects) > 0 {
		return defects
	}

	hasGo := false
	hasGoMod := false
	hasTests := false
	for p := range allArtifacts {
		lower := strings.ToLower(strings.TrimPrefix(filepath.ToSlash(filepath.Clean(p)), "./"))
		if strings.HasSuffix(lower, ".go") {
			hasGo = true
		}
		if strings.HasSuffix(lower, "_test.go") {
			hasTests = true
		}
		if lower == "go.mod" {
			hasGoMod = true
		}
	}
	if !hasGo {
		return nil
	}

	tmpDir, err := os.MkdirTemp("", "strix-govet-*")
	if err != nil {
		return nil
	}
	defer os.RemoveAll(tmpDir)

	for rel, content := range allArtifacts {
		cleanRel := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(rel)), "./")
		if strings.HasPrefix(cleanRel, "..") || filepath.IsAbs(cleanRel) {
			continue
		}
		dst := filepath.Join(tmpDir, cleanRel)
		if mkErr := os.MkdirAll(filepath.Dir(dst), 0755); mkErr != nil {
			continue
		}
		_ = os.WriteFile(dst, []byte(content), 0644)
	}
	if !hasGoMod {
		mod := strings.TrimSpace(modulePath)
		if mod == "" {
			mod = "app"
		}
		_ = os.WriteFile(filepath.Join(tmpDir, "go.mod"), []byte(fmt.Sprintf("module %s\n\ngo 1.22\n", mod)), 0644)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "go", "vet", "./...")
	cmd.Dir = tmpDir
	cmd.Env = append(os.Environ(), "GOPROXY=off", "GONOSUMDB=*")
	out, vetErr := cmd.CombinedOutput()
	if vetErr != nil {
		outStr := strings.TrimSpace(string(out))
		// Tolerate uncached external module resolution failures in offline scratch checks.
		if isOfflineModuleError(outStr) {
			return nil
		}
		return formatGoToolDefects("go vet", outStr, vetErr)
	}

	if hasTests {
		testCtx, testCancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer testCancel()
		tCmd := exec.CommandContext(testCtx, "go", "test", "-timeout", "15s", "./...")
		tCmd.Dir = tmpDir
		tCmd.Env = append(os.Environ(), "GOPROXY=off", "GONOSUMDB=*")
		tOut, testErr := tCmd.CombinedOutput()
		if testErr != nil {
			tStr := strings.TrimSpace(string(tOut))
			if isOfflineModuleError(tStr) {
				return nil
			}
			return formatGoToolDefects("go test", tStr, testErr)
		}
	}
	return nil
}

func isOfflineModuleError(outStr string) bool {
	return strings.Contains(outStr, "no required module provides package") ||
		strings.Contains(outStr, "missing go.sum entry") ||
		strings.Contains(outStr, "GOPROXY=off") ||
		strings.Contains(outStr, "module lookup disabled")
}

func formatGoToolDefects(tool, outStr string, err error) []string {
	var lines []string
	for _, line := range strings.Split(outStr, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "# ") {
			continue
		}
		lines = append(lines, line)
		if len(lines) >= 6 {
			break
		}
	}
	if len(lines) == 0 {
		return []string{fmt.Sprintf("%s failed: %v", tool, err)}
	}
	return []string{tool + ": " + strings.Join(lines, "; ")}
}
