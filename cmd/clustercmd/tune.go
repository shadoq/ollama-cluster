package clustercmd

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
)

// --- tune -------------------------------------------------------------------

func tuneCmd() *cobra.Command {
	var draft, parallel, cache int
	var cpuMoE string
	var clear bool
	cmd := &cobra.Command{
		Use:   "tune [<model>] [--draft N] [--parallel N] [--cpu-moe on|off] [--moe-cache MiB] [--clear]",
		Short: "Show or set the run settings of a model on this machine (drafts, slots, MoE experts in RAM)",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			m, err := clusterMain(cmd)
			if err != nil {
				return err
			}
			ctx := cmd.Context()
			flags := cmd.Flags()
			edit := flags.Changed("draft") || flags.Changed("parallel") || flags.Changed("cpu-moe") || flags.Changed("moe-cache") || clear
			if len(args) == 0 {
				if edit {
					return errors.New("name the model to change")
				}
				printTunings(ctx, m)
				return nil
			}
			model := args[0]
			cfg := m.config()
			t, had := cfg.TuningFor(model)
			if !edit {
				if !had {
					fmt.Printf("%s has no profile: it runs with its own settings.\n", model)
					fmt.Printf("Find the best ones with 'ollama cluster bench %s --tune'.\n", model)
					return nil
				}
				printTuning(model, t, tuneStale(ctx, m, model, t))
				return nil
			}

			if clear {
				t = cluster.Tuning{}
			}
			if flags.Changed("draft") {
				if draft < 0 {
					t.Draft = nil
				} else {
					t.Draft = intp(draft)
				}
			}
			if flags.Changed("parallel") {
				t.Parallel = parallel
			}
			if flags.Changed("cpu-moe") {
				switch cpuMoE {
				case "on":
					t.CPUMoE = true
				case "off":
					t.CPUMoE, t.MoECacheMiB = false, 0
				default:
					return fmt.Errorf("--cpu-moe: %q is not on or off", cpuMoE)
				}
			}
			if flags.Changed("moe-cache") {
				t.MoECacheMiB = cache
				if cache > 0 {
					t.CPUMoE = true
				}
			}
			// a profile set by hand is no longer the measured one
			t.Tuned = nil
			if err := t.Validate(); err != nil {
				return err
			}
			cfg.Tuning = cloneTuning(cfg.Tuning)
			cfg.SetTuning(model, t)
			if err := m.api.saveConfig(ctx, cfg); err != nil {
				return err
			}
			if !m.installed(cmd, model) {
				fmt.Printf("Note: %s is not installed; the profile applies once it is.\n", model)
			}
			if t.Empty() {
				fmt.Printf("%s has no profile now: it runs with its own settings.\n", model)
			} else {
				printTuning(model, t, nil)
			}
			fmt.Println("A loaded model keeps its settings until it is loaded again ('ollama stop <model>').")
			return nil
		},
	}
	cmd.Flags().IntVar(&draft, "draft", 0, "draft_num_predict: tokens MTP or the draft model guesses ahead; 0 turns it off, -1 keeps the model's value")
	cmd.Flags().IntVar(&parallel, "parallel", 0, "parallel slots for this model instead of OLLAMA_NUM_PARALLEL; 0 keeps the server default")
	cmd.Flags().StringVar(&cpuMoE, "cpu-moe", "", "on: keep the MoE experts in RAM (for a MoE model larger than the GPU); off: on the GPU as far as they fit")
	cmd.Flags().IntVar(&cache, "moe-cache", 0, "MiB of GPU memory that caches the experts used most (implies --cpu-moe on); 0: no cache")
	cmd.Flags().BoolVar(&clear, "clear", false, "remove the profile (other flags then start a new one)")
	return cmd
}

// printTuning prints one profile and why it may be stale.
func printTuning(model string, t cluster.Tuning, stale []string) {
	if r := t.Tuned; r != nil && r.Place != "" {
		if t.Empty() {
			fmt.Printf("%s: %s, model's own settings\n", model, placeText(r.Place))
		} else {
			fmt.Printf("%s: %s, %s\n", model, placeText(r.Place), t)
		}
		fmt.Printf("  placement saved as the rule 'ollama cluster policy model %s %s'\n", model, r.Place)
	} else {
		fmt.Printf("%s: %s\n", model, t)
	}
	if r := t.Tuned; r != nil {
		line := fmt.Sprintf("  measured %s", r.At.Local().Format("2006-01-02 15:04"))
		if r.GPU != "" {
			line += " on " + r.GPU
		}
		if r.LlamaCpp != "" {
			line += ", llama.cpp " + r.LlamaCpp
		}
		fmt.Println(line)
		if r.BaseTG > 0 {
			fmt.Printf("  tg %.1f tok/s (own settings %.1f), pp %.1f tok/s (own settings %.1f), goal %s\n", r.TG, r.BaseTG, r.PP, r.BasePP, goalText(r.Goal))
		} else {
			fmt.Printf("  tg %.1f tok/s, pp %.1f tok/s, goal %s\n", r.TG, r.PP, goalText(r.Goal))
		}
	} else {
		fmt.Println("  set by hand")
	}
	for _, s := range stale {
		fmt.Printf("  stale: %s - measure again with 'ollama cluster bench %s --tune'\n", s, model)
	}
}

// printTunings lists the profiles of all models.
func printTunings(ctx context.Context, m *mainOllama) {
	cfg := m.config()
	if len(cfg.Tuning) == 0 {
		fmt.Println("No model has a profile: every model runs with its own settings.")
		fmt.Println("Find the best settings of a model with 'ollama cluster bench <model> --tune'.")
		return
	}
	names := make([]string, 0, len(cfg.Tuning))
	for n := range cfg.Tuning {
		names = append(names, n)
	}
	sort.Strings(names)
	for i, n := range names {
		if i > 0 {
			fmt.Println()
		}
		printTuning(n, cfg.Tuning[n], tuneStale(ctx, m, n, cfg.Tuning[n]))
	}
}

// tuneStale lists why a measured profile no longer matches: another model
// file, GPU or llama.cpp build than the one it was measured with.
func tuneStale(ctx context.Context, m *mainOllama, model string, t cluster.Tuning) []string {
	r := t.Tuned
	if r == nil {
		return nil
	}
	var stale []string
	if r.Digest != "" {
		var tags api.ListResponse
		if err := m.api.do(ctx, http.MethodGet, "/api/tags", nil, &tags); err == nil {
			for _, tag := range tags.Models {
				if sameModel(tag.Name, model) && tag.Digest != r.Digest {
					stale = append(stale, "the model was updated since")
				}
			}
		}
	}
	if r.LlamaCpp != "" && m.status.LlamaCpp != "" && r.LlamaCpp != m.status.LlamaCpp {
		stale = append(stale, fmt.Sprintf("measured with llama.cpp %s, Ollama now has %s", r.LlamaCpp, m.status.LlamaCpp))
	}
	if r.GPU != "" {
		if info, err := tuneInfo(ctx, m, model); err == nil && info.gpuName != "" && info.gpuName != r.GPU {
			stale = append(stale, fmt.Sprintf("measured on %s, this machine has %s", r.GPU, info.gpuName))
		}
	}
	return stale
}

// tuningSummary is the line about profiles in policy and status.
func tuningSummary(c *cluster.Config) string {
	if len(c.Tuning) == 0 {
		return ""
	}
	names := make([]string, 0, len(c.Tuning))
	for n := range c.Tuning {
		names = append(names, n)
	}
	sort.Strings(names)
	return fmt.Sprintf("%d model profile(s): %s", len(names), strings.Join(names, ", "))
}
