"""Tkinter GUI for the 3-D packing and routing metaheuristics."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from matplotlib import colormaps
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
except ImportError as exc:  # Give a useful error instead of an obscure backend failure.
    raise SystemExit("The GUI requires matplotlib: pip install matplotlib") from exc

from metaheuristics import genetic_algorithm, simulated_annealing, tabu_search
from compare_knapsack_heuristics import historical_genetic_algorithm
from historical_hybrid import historical_hybrid_ga
from anchor_sa import anchor_repair_simulated_annealing
from vlsi_sa import vlsi_blend_simulated_annealing
from integrated_search import integrated_search
from sandwich_search import sandwich_search
from ghost_truck_search import ghost_sandwich_search
from persistent_search import persistent_search
from population_persistent import population_persistent_search
from mlx_ga import mlx_genetic_algorithm
from instance_io import DEFAULT_INSTANCE_PATH, load_instance
from bks_io import load_bks, save_bks
from exact_benders import exact_benders
from constructive_heuristics import HEURISTICS, run_heuristic
from packing_bounds_panel import BoundsPanel
from packing_search_gui import MODELS as KNAPSACK_MODELS, prepare_search, run_search


ANCHOR_SCHEDULES = {
    "Adaptive reheating": "reheating",
    "Relaxation": "relaxation",
    "Manual / cooperative": None,
}

PARAMETERS = {
    **dict.fromkeys(KNAPSACK_MODELS, ()),
    "Integrated Search": (),
    "Sandwich Search": (
        ("inner_population_size", "Inner population", "4", int),
        ("inner_slice_seconds", "Refinement slice (s)", "0.1", float),
        ("inner_cooling_horizon", "Inner cooling duration (s)", "", float),
        ("active_inner_limit", "Live allocation searches", "16", int),
        ("initial_temperature", "Initial temperature (auto if blank)", "", float),
        ("inner_time_share", "Allocation search time share", "0.25", float),
        ("bound_share", "Bound search fraction", "0.5", float),
        ("bound_focus", "Bound focus (current/decision)", "current", str),
        ("master_cooling_horizon", "Master cooling duration (s)", "30", float),
        ("cooling", "Legacy cooling per move (optional)", "", float),
        ("minimum_temperature", "Minimum temperature", "0.01", float),
    ),
    "Ghost Sandwich": (
        ("inner_population_size", "Inner population", "4", int),
        ("inner_slice_seconds", "Refinement slice (s)", "0.1", float),
        ("inner_cooling_horizon", "Inner cooling duration (s)", "", float),
        ("active_inner_limit", "Live allocation searches", "16", int),
        ("initial_temperature", "Initial temperature (auto if blank)", "", float),
        ("inner_time_share", "Allocation search time share", "0.25", float),
        ("master_cooling_horizon", "Master cooling duration (s)", "30", float),
        ("cooling", "Legacy cooling per move (optional)", "", float),
        ("minimum_temperature", "Minimum temperature", "0.01", float),
        ("route_cache_limit", "Cached customer sets", "10000", int),
    ),
    "Persistent Search": (
        ("cooling_horizon", "Cooling duration (s)", "", float),
        ("repair_backend", "Repair backend (native/mlx)", "native", str),
    ),
    "Cooperative Persistent Search": (
        ("population_size", "Population", "4", int),
        ("cotrans_probability", "Cooperative transition", "1.0", float),
        ("cooperation_share", "Cooperation time share", "0.25", float),
        ("cooling_horizon", "Cooling duration (s)", "", float),
        ("cooperation_temperature", "Cooperative temperature", "fitness", str),
        ("cooperation_min_slice", "Min. repair slice (s)", "0.001", float),
        ("repair_backend", "Repair backend (native/mlx)", "native", str),
    ),
    "Exact Benders": (
        ("workers", "Solver workers", "4", int),
        ("routing_bounds", "Routing bounds (0/1)", "1", int),
        ("master_seconds", "Initial master slice (s)", "10", float),
        ("packing_seconds", "Initial packing slice (s)", "30", float),
    ),
    "Genetic Algorithm": (
        ("population_size", "Population", "80", int),
        ("generations", "Generations", "300", int),
        ("elite_fraction", "Elite fraction", "0.10", float),
        ("mutation_rate", "Mutation rate", "0.20", float),
        ("tournament_size", "Tournament size", "3", int),
        ("selection_mutation_rate", "Selection mutation", "0.08", float),
        ("immigrant_fraction", "Immigrant fraction", "0.05", float),
    ),
    "MLX Genetic Algorithm": (
        ("population_size", "Population", "128", int),
        ("generations", "Generations", "10000", int),
        ("tournament_size", "Tournament size", "2", int),
        ("elite_fraction", "Elite fraction", "0", float),
        ("immigrant_fraction", "Immigrant fraction", "0.05", float),
        ("crossover_rate", "Crossover", "0.8", float),
        ("expected_mutations", "Selected mutations", "1", float),
        ("excluded_mutations", "Excluded mutations", "0.25", float),
        ("swap_probability", "Position swap probability", "0.2", float),
        ("replacement_probability", "Replacement probability", "0.2", float),
        ("mutation_scale", "Coordinate step scale", "0.05", float),
        ("progress_interval", "Output every generations", "50", int),
    ),
    "Historical C GA": (
        ("population_size", "Population", "150", int),
        ("mutation_rate", "Mutation", "0.005", float),
        ("heuristic_mutation_rate", "Heuristic mutation", "0.005", float),
        ("crossover_rate", "Crossover", "0.60", float),
        ("selection_pressure", "Selection pressure", "2.0", float),
        ("niche_size", "Niche size", "0", int),
        ("location_code", "Location (absolute/relative)", "absolute", str),
        ("scaling", "Fitness scaling (0/1)", "1", int),
        ("annealing", "Mutation annealing (0/1)", "0", int),
        ("progress_interval", "Output every generations", "100", int),
    ),
    "Historical Hybrid GA": (
        ("master_iterations", "Master transitions", "30", int),
        ("local_search_seconds", "Seconds per vehicle", "0.10", float),
        ("initial_temperature", "Master temperature", "", float),
        ("cooling_rate", "Master cooling", "0.97", float),
        ("population_size", "C population", "150", int),
        ("mutation_rate", "Mutation", "0.005", float),
        ("heuristic_mutation_rate", "Heuristic mutation", "0.005", float),
        ("crossover_rate", "Crossover", "0.60", float),
        ("selection_pressure", "Selection pressure", "2.0", float),
        ("niche_size", "Niche size", "0", int),
        ("location_code", "Location", "absolute", str),
        ("scaling", "Scaling (0/1)", "1", int),
        ("annealing", "Annealing (0/1)", "0", int),
        ("progress_interval", "Output every transitions", "1", int),
    ),
    "Simulated Annealing": (
        ("iterations", "Iterations", "20000", int),
        ("initial_temperature", "Initial temperature", "", float),
        ("cooling_rate", "Cooling rate", "0.9995", float),
        ("population_size", "SA population", "50", int),
        ("cotrans_probability", "Cooperative transition", "0.10", float),
        ("cooperative_interval", "Coop interval", "100", int),
        ("parallel_workers", "Workers (0=auto)", "0", int),
        ("absolute_relaxation_steps", "Absolute relax steps", "0", int),
        ("absolute_backend", "Absolute backend", "auto", str),
        ("penalty_mode", "Penalty (volume/profit)", "volume", str),
        ("overlap_penalty_multiplier", "Volume penalty multiplier", "1", float),
        ("clip_bounds", "Clip at container bounds", "1", int),
        ("boundary_strength", "Boundary distance strength", "1", float),
        ("mlx_compaction_bias", "MLX compaction bias", "0", float),
        ("rotation_probability", "MLX rotation probability", "0.10", float),
        ("dispatch", "MLX dispatch", "staged", str),
        ("overlap_directed_probability", "MLX overlap-directed probability", "0", float),
        ("single_axis_probability", "MLX single-axis move probability", "0", float),
        ("snap_probability", "MLX contact-snap probability", "0", float),
        ("swap_probability", "MLX insider-position-swap probability", "0", float),
        ("selection_swap_probability", "MLX insider/outsider-swap probability", "0", float),
        ("compaction_probability", "MLX maximal-compaction probability", "0", float),
        ("large_move_probability", "MLX large-translation probability", "0", float),
        ("large_move_scale", "MLX large-translation scale", "3", float),
    ),
    "VLSI Blend SA": (
        ("iterations", "Iterations", "20000", int),
        ("initial_temperature", "Initial temperature", "", float),
        ("cooling_rate", "Cooling rate", "0.9995", float),
        ("population_size", "Population", "4", int),
        ("exchange_probability", "Group exchange probability", "0.35", float),
        ("max_group", "Maximum group size", "3", int),
        ("greedy_density_init", "Greedy init: profit/volume", "1", int),
        ("greedy_profit_init", "Greedy init: total profit", "1", int),
    ),
    "Anchor-Repair SA": (
        ("iterations", "Iterations", "20000", int),
        ("initial_temperature", "Initial temperature", "", float),
        ("cooling_rate", "Cooling rate", "0.9995", float),
        ("population_size", "Population", "50", int),
        ("cotrans_probability", "Cooperative transition", "0.10", float),
        ("cooperative_interval", "Coop interval", "1", int),
        ("constructive_seed", "Constructive seed", "0", int),
    ),
    "Tabu Search": (
        ("iterations", "Iterations", "2000", int),
        ("neighborhood_size", "Neighborhood size", "50", int),
        ("tenure", "Tabu tenure", "20", int),
    ),
}


FORCE_SA_MODES = {
    "MLX Force SA — Box acceptance": "box",
    "MLX Force SA — Packing acceptance": "packing",
}
for name in FORCE_SA_MODES:
    PARAMETERS[name] = tuple(p for p in PARAMETERS["Simulated Annealing"]
        if p[0] not in ("absolute_backend", "absolute_relaxation_steps",
                        "parallel_workers", "mlx_compaction_bias", "dispatch",
                        "overlap_directed_probability", "single_axis_probability",
                        "snap_probability", "swap_probability",
                        "selection_swap_probability",
                        "compaction_probability", "large_move_probability",
                        "large_move_scale")) + (
        ("force_strength", "Maximum force step", "3", float),)
SA_TEMPERATURE_METHODS = ("VLSI Blend SA", "Simulated Annealing", "Anchor-Repair SA", *FORCE_SA_MODES)
PERSISTENT_TEMPERATURE_METHODS = ("Persistent Search", "Cooperative Persistent Search")


def _box_faces(position, dims):
    x, y, z = position
    dx, dy, dz = dims
    p = [(x, y, z), (x + dx, y, z), (x, y + dy, z), (x + dx, y + dy, z),
         (x, y, z + dz), (x + dx, y, z + dz),
         (x, y + dy, z + dz), (x + dx, y + dy, z + dz)]
    return [[p[i] for i in face] for face in
            ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))]


class SolverGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("3DKP-CVRP Metaheuristics")
        self.geometry("1200x780")
        self.minsize(900, 650)
        self.events = queue.Queue()
        self.param_vars = {}
        self.population_frames = deque()
        self.population_ack = None
        self.display_done = False
        self.instance = None
        self.current_solution = None
        self.running = False
        self.stop_event = threading.Event()
        self.temperature_updates = None
        self.temperature_scale = None
        self.temperature_value = tk.DoubleVar(value=0.0)
        self.temperature_label = tk.StringVar(value="Temperature: —")
        self._build_controls()
        self._build_plot()
        self.after(100, self._poll_events)

    def _build_controls(self):
        panel = ttk.Frame(self, padding=8)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)

        self.control_notebook = ttk.Notebook(panel)
        self.control_notebook.grid(row=0, column=0, sticky="nsew")
        controls = ttk.Frame(self.control_notebook, padding=7)
        self.progress_tab = ttk.Frame(self.control_notebook, padding=7)
        self.control_notebook.add(controls, text="Configuration")
        self.control_notebook.add(self.progress_tab, text="Progress")

        ttk.Label(controls, text="Solver", font=("TkDefaultFont", 13, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.algorithm = tk.StringVar(value="Genetic Algorithm")
        self.anchor_schedule = tk.StringVar(value="Adaptive reheating")
        combo = ttk.Combobox(controls, textvariable=self.algorithm,
                             values=list(PARAMETERS), state="readonly", width=23)
        combo.grid(row=1, column=0, columnspan=2, sticky="ew")
        combo.bind("<<ComboboxSelected>>", lambda _event: self._show_parameters())

        instance_box = ttk.LabelFrame(controls, text="Instance", padding=7)
        instance_box.grid(row=2, column=0, columnspan=2, sticky="ew", pady=10)
        self.instance_path = tk.StringVar(value=str(DEFAULT_INSTANCE_PATH))
        self.trucks = tk.StringVar(value="2")
        self.gamma = tk.StringVar(value="1.0")
        ttk.Label(instance_box, text="File").grid(row=0, column=0, sticky="w", padx=(0, 7), pady=2)
        ttk.Entry(instance_box, textvariable=self.instance_path, width=24).grid(
            row=0, column=1, sticky="ew", pady=2)
        ttk.Button(instance_box, text="Browse…", command=self._browse_instance).grid(
            row=1, column=1, sticky="ew", pady=(1, 5))
        self._entry(instance_box, 2, "Trucks", self.trucks)
        self._entry(instance_box, 3, "Travel multiplier", self.gamma)
        ttk.Button(instance_box, text="Load BKS…", command=self._load_bks).grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        ttk.Button(instance_box, text="Save BKS…", command=self._save_bks).grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        self.params_frame = ttk.LabelFrame(controls, text="Main parameters", padding=7)
        self.params_frame.grid(row=3, column=0, columnspan=2, sticky="ew")
        self._show_parameters()

        common = ttk.LabelFrame(controls, text="Run", padding=7)
        common.grid(row=4, column=0, columnspan=2, sticky="ew", pady=10)
        self.seed = tk.StringVar(value="42")
        self.time_limit = tk.StringVar(value="300")
        self.seed_entry = self._entry(common, 0, "Random seed", self.seed)
        self._previous_run_settings = None
        self.bind("<Destroy>", self._stop_on_close, add="+")
        self._entry(common, 1, "Time limit (s)", self.time_limit)
        self.show_population = tk.BooleanVar(value=False)
        self.population_checkbox = ttk.Checkbutton(
            common, text="Show all population members", variable=self.show_population)
        self.population_checkbox.grid(row=2, column=0, columnspan=2, sticky="w")
        self.allow_rotations = tk.BooleanVar(value=True)
        ttk.Checkbutton(common, text="Allow box rotations", variable=self.allow_rotations).grid(
            row=4, column=0, columnspan=2, sticky="w")
        self.allow_unassigned = tk.BooleanVar(value=True)
        self.unassigned_checkbox = ttk.Checkbutton(
            common, text="Allow truck 0 (exclude boxes)", variable=self.allow_unassigned,
            state="disabled")
        self.unassigned_checkbox.grid(row=3, column=0, columnspan=2, sticky="w")
        button_bar = ttk.Frame(panel, padding=(0, 8, 0, 0))
        button_bar.grid(row=1, column=0, sticky="ew")
        button_bar.columnconfigure((0, 1), weight=1)
        self.run_button = ttk.Button(button_bar, text="Run", command=self._start)
        self.run_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.stop_button = ttk.Button(button_bar, text="Stop", command=self._stop,
                                      state="disabled")
        self.stop_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        history_frame = ttk.LabelFrame(self.progress_tab, text="Progress history", padding=4)
        history_frame.pack(fill=tk.BOTH, expand=True)
        self.status_history = tk.Text(history_frame, width=31, height=8, wrap="word",
                                      state="disabled")
        scrollbar = ttk.Scrollbar(history_frame, orient="vertical",
                                  command=self.status_history.yview)
        self.status_history.configure(yscrollcommand=scrollbar.set)
        self.status_history.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._append_status("Ready")
        self._build_heuristics_panel()
        self.bounds_panel = BoundsPanel(self.control_notebook, self)
        self.control_notebook.add(self.bounds_panel, text="Bounds")

    def _build_heuristics_panel(self):
        self.heuristics_tab = ttk.Frame(self.control_notebook, padding=7)
        self.control_notebook.add(self.heuristics_tab, text="Heuristics")
        tab = self.heuristics_tab
        ttk.Label(tab, text="Constructive / greedy heuristics",
                  font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        ttk.Label(tab, text="Uses the file, trucks, travel multiplier and seed from Configuration.\n"
                  "No SA/GA search. Times include initialization and C compilation.\n"
                  "Stop takes effect between heuristics; the solver time limit does not apply.",
                  wraplength=510).pack(anchor="w", pady=8)
        self.heuristic_name = tk.StringVar(value=next(iter(HEURISTICS)))
        combo = ttk.Combobox(tab, textvariable=self.heuristic_name,
                             values=list(HEURISTICS), state="readonly", width=40)
        combo.pack(fill=tk.X)
        self.heuristic_description = tk.StringVar(value=HEURISTICS[self.heuristic_name.get()])
        combo.bind("<<ComboboxSelected>>", lambda _event:
                   self.heuristic_description.set(HEURISTICS[self.heuristic_name.get()]))
        ttk.Label(tab, textvariable=self.heuristic_description, wraplength=510).pack(
            anchor="w", pady=8)
        buttons = ttk.Frame(tab)
        buttons.pack(fill=tk.X)
        self.heuristic_run_button = ttk.Button(buttons, text="Run selected",
                                               command=self._start_heuristics)
        self.heuristic_run_button.pack(side=tk.LEFT)
        self.heuristic_all_button = ttk.Button(buttons, text="Run all",
                                               command=lambda: self._start_heuristics(all_methods=True))
        self.heuristic_all_button.pack(side=tk.LEFT, padx=8)
        self.heuristic_status = tk.StringVar(value="Select a result to view its packing and routes.")
        ttk.Label(tab, textvariable=self.heuristic_status, wraplength=510).pack(anchor="w", pady=8)
        columns = ("method", "objective", "revenue", "travel", "items", "seconds")
        self.heuristic_table = ttk.Treeview(tab, columns=columns, show="headings", height=15)
        for column, title, width in zip(columns,
                ("Heuristic", "Objective", "Revenue", "Travel", "Items", "Seconds"),
                (210, 70, 70, 60, 45, 65)):
            self.heuristic_table.heading(column, text=title)
            self.heuristic_table.column(column, width=width, minwidth=35,
                                        anchor="w" if column == "method" else "e")
        self.heuristic_table.pack(fill=tk.BOTH, expand=True)
        self.heuristic_table.bind("<<TreeviewSelect>>", self._select_heuristic_result)
        self.heuristic_results = {}
        self.heuristics_running = False

    def _select_heuristic_result(self, _event=None):
        if self.running and not self.heuristics_running:
            return
        selected = self.heuristic_table.selection()
        if not selected:
            return
        instance, name, result, error = self.heuristic_results[selected[0]]
        self.heuristic_status.set(error or name)
        if result is not None:
            self.instance = instance
            self._draw_solution(result, name)

    def _start_heuristics(self, all_methods=False):
        if self.running or self.population_frames:
            return
        try:
            trucks = int(self.trucks.get())
            if trucks < 1:
                raise ValueError("Trucks must be positive")
            instance = load_instance(self.instance_path.get(), m=trucks, gamma=float(self.gamma.get()))
            instance["allow_rotations"] = self.allow_rotations.get()
            seed = int(self.seed.get()) if self.seed.get().strip() else None
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid heuristic configuration", str(exc))
            return
        names = list(HEURISTICS) if all_methods else [self.heuristic_name.get()]
        self.instance = instance
        self.current_solution = None
        self.heuristic_table.delete(*self.heuristic_table.get_children())
        self.heuristic_results.clear()
        self.running = True
        self.heuristics_running = True
        self.stop_event = threading.Event()
        self.temperature_updates = None
        for button in (self.run_button, self.heuristic_run_button, self.heuristic_all_button):
            button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.heuristic_status.set("Running… Select completed rows to inspect them.")
        self.control_notebook.select(self.heuristics_tab)

        def work():
            for name in names:
                if self.stop_event.is_set():
                    break
                self.events.put(("heuristic_status", f"Running {name}…"))
                try:
                    result = run_heuristic(instance, name, seed=seed)
                    payload = (instance, name, result, None)
                except Exception as exc:
                    payload = (instance, name, None, str(exc))
                self.events.put(("heuristic_result", payload))
            self.events.put(("heuristics_done", None))

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _entry(parent, row, label, variable):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 7), pady=2)
        entry = ttk.Entry(parent, textvariable=variable, width=11)
        entry.grid(row=row, column=1, sticky="ew", pady=2)
        return entry

    def _stop_on_close(self, event):
        if event.widget is self:
            self.stop_event.set()

    def _show_parameters(self):
        if hasattr(self, "unassigned_checkbox"):
            self.unassigned_checkbox.configure(state="normal" if
                not self.running and self.algorithm.get() in ("Anchor-Repair SA", "MLX Genetic Algorithm") else "disabled")
        if hasattr(self, "population_checkbox"):
            self.population_checkbox.configure(
                state="disabled" if self.running or self.algorithm.get() in (*KNAPSACK_MODELS, "Tabu Search", "Exact Benders", "Integrated Search", "Sandwich Search", "Ghost Sandwich", "Persistent Search") else "normal")
        for child in self.params_frame.winfo_children():
            child.destroy()
        self.param_vars.clear()
        if self.algorithm.get() in KNAPSACK_MODELS:
            if self._previous_run_settings is None:
                self._previous_run_settings = (self.seed.get(), self.time_limit.get())
                self.seed.set("0")
                self.time_limit.set("3600")
            self.seed_entry.configure(state="disabled")
            ttk.Label(self.params_frame, wraplength=320, justify="left",
                      text="One container · integer profits · no weights\n"
                           "Set travel multiplier to 0. Enhanced bounds, one worker, seed 0. "
                           "Time includes initialization and model construction.").grid(sticky="w")
        elif getattr(self, "_previous_run_settings", None) is not None:
            seed, limit = self._previous_run_settings
            self.seed.set(seed)
            self.time_limit.set(limit)
            self.seed_entry.configure(state="normal")
            self._previous_run_settings = None
        anchor = self.algorithm.get() == "Anchor-Repair SA"
        if anchor:
            ttk.Label(self.params_frame, text="Schedule").grid(row=0, column=0, sticky="w")
            selector = ttk.Combobox(self.params_frame, textvariable=self.anchor_schedule,
                                    values=tuple(ANCHOR_SCHEDULES), state="readonly", width=22)
            selector.grid(row=0, column=1, columnspan=3, sticky="ew", pady=(0, 4))
            selector.bind("<<ComboboxSelected>>", lambda _event: self._show_parameters())
            schedule = ANCHOR_SCHEDULES[self.anchor_schedule.get()]
            if schedule:
                self.temperature_scale = None
                info = ("Adaptive cooling with reheats after 5, 15, 60 and 180 minutes."
                        if schedule == "reheating" else
                        "Relaxation uses 20 equal time intervals, scaled by total profit.")
                ttk.Label(self.params_frame, wraplength=310, justify="left",
                          text="Accelerated single chain · time limit in seconds\n"
                               "Use one truck, zero travel cost, integer profits, no weight "
                               "capacity and allow truck 0.\n" + info).grid(
                                   row=1, column=0, columnspan=4, sticky="w", pady=4)
                return
        parameters = PARAMETERS[self.algorithm.get()]
        for index, (key, label, default, _cast) in enumerate(parameters):
            variable = tk.StringVar(value=default)
            self.param_vars[key] = variable
            row, group = divmod(index, 2)
            row += int(anchor)
            column = group * 2
            ttk.Label(self.params_frame, text=label).grid(
                row=row, column=column, sticky="w", padx=(0, 5), pady=2)
            if key in ("clip_bounds", "greedy_density_init", "greedy_profit_init", "constructive_seed"):
                widget = ttk.Checkbutton(self.params_frame, variable=variable, onvalue="1", offvalue="0")
            elif key == "dispatch":
                widget = ttk.Combobox(self.params_frame, textvariable=variable,
                                      values=("staged", "homogeneous"), state="readonly", width=12)
            elif key == "penalty_mode":
                widget = ttk.Combobox(self.params_frame, textvariable=variable,
                                      values=("volume", "profit"), state="readonly", width=9)
            elif key == "cooperation_temperature":
                widget = ttk.Combobox(self.params_frame, textvariable=variable,
                                      values=("fitness", "loss"), state="readonly", width=9)
            else:
                widget = ttk.Entry(self.params_frame, textvariable=variable, width=9)
            widget.grid(row=row, column=column + 1, sticky="ew",
                        padx=(0, 10) if group == 0 else 0, pady=2)
        self.temperature_scale = None
        if self.algorithm.get() == "Ghost Sandwich":
            ttk.Label(self.params_frame, text="Search charges travel through all allocated customers; only packed boxes earn revenue.\nDisplayed and saved solutions visit only delivered customers. Route caching is enabled.",
                      wraplength=620).grid(row=(len(parameters) + 1) // 2, column=0,
                                           columnspan=4, sticky="w", pady=(6, 0))
        if self.algorithm.get() in ("Persistent Search", "Cooperative Persistent Search"):
            help_text = "Linear cooling: blank duration uses the runtime; a longer duration cools more slowly."
            if self.algorithm.get() == "Cooperative Persistent Search":
                help_text += "\nTemperature: fitness = original; loss = calibrated from repair losses.\nTrial settings: loss temperature and 0.02 s minimum repair slice. Population must be ≥ 2."
            else:
                help_text += "\nFor multiple individuals, select Cooperative Persistent Search."
            ttk.Label(self.params_frame, text=help_text, wraplength=620).grid(
                row=(len(parameters) + 1) // 2, column=0, columnspan=4,
                sticky="w", pady=(6, 0))
        if self.algorithm.get() in (*SA_TEMPERATURE_METHODS, *PERSISTENT_TEMPERATURE_METHODS):
            row = (len(parameters) + 1) // 2
            if anchor or self.algorithm.get() in PERSISTENT_TEMPERATURE_METHODS:
                row += 1
            ttk.Label(self.params_frame, textvariable=self.temperature_label).grid(
                row=row, column=0, columnspan=4, sticky="w", pady=(8, 0))
            self.temperature_scale = ttk.Scale(
                self.params_frame, from_=0.0, to=100.0,
                variable=self.temperature_value, command=self._temperature_changed,
                state="disabled",
            )
            self.temperature_scale.grid(row=row + 1, column=0, columnspan=4, sticky="ew")

    def _temperature_changed(self, value):
        temperature = float(value)
        self.temperature_label.set(f"Temperature: {temperature:.6g}")
        if self.running and self.temperature_updates is not None:
            self.temperature_updates.put(temperature)

    def _append_status(self, message):
        self.status_history.configure(state="normal")
        self.status_history.insert("end", message + "\n")
        self.status_history.see("end")
        self.status_history.configure(state="disabled")

    def _clear_status(self):
        self.status_history.configure(state="normal")
        self.status_history.delete("1.0", "end")
        self.status_history.configure(state="disabled")

    def _browse_instance(self):
        selected = filedialog.askopenfilename(
            title="Select 3DKP-CVRP instance",
            initialdir=str(Path(self.instance_path.get()).expanduser().parent),
            filetypes=(("JSON instance", "*.json"), ("All files", "*.*")),
        )
        if selected:
            self.instance_path.set(selected)
            try:
                selected_instance = load_instance(selected)
                self.trucks.set(str(selected_instance["m"]))
                self.gamma.set(str(selected_instance["gamma"]))
            except (OSError, ValueError) as exc:
                messagebox.showerror("Invalid instance", str(exc))

    def _load_bks(self):
        if self.running or self.population_frames:
            messagebox.showinfo("Solver running", "Stop the current solver before loading a BKS.")
            return
        current = Path(self.instance_path.get()).expanduser()
        selected = filedialog.askopenfilename(
            title="Load best-known solution",
            initialdir=str(current.parent),
            initialfile=current.stem + ".bks.json",
            filetypes=(("Best-known solution", "*.bks.json"), ("JSON", "*.json")),
        )
        if not selected:
            return
        try:
            instance, solution = load_bks(selected)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Invalid BKS", str(exc))
            return
        self.instance = instance
        self.instance_path.set(instance["source"])
        self.trucks.set(str(instance["m"]))
        self.gamma.set(str(instance["gamma"]))
        self._clear_status()
        self._append_status(f"Loaded BKS: {selected}")
        self._draw_solution(solution, "Best-known solution (BKS)")
        self.control_notebook.select(self.progress_tab)

    def _save_bks(self):
        if self.running or self.population_frames:
            messagebox.showinfo("Solver running", "Stop the current solver before saving a BKS.")
            return
        solution = self.current_solution
        if solution is None or self.instance is None:
            messagebox.showinfo("No solution", "Run a solver or load a BKS before saving.")
            return
        if solution.best_feasible_solution is not None:
            solution = solution.best_feasible_solution
        if solution.is_feasible is False:
            messagebox.showinfo("No feasible solution", "The current result has no feasible solution to save.")
            return
        source = Path(self.instance["source"])
        selected = filedialog.asksaveasfilename(
            title="Save best-known solution",
            initialdir=str(source.parent),
            initialfile=source.stem + ".bks.json",
            defaultextension=".bks.json",
            filetypes=(("Best-known solution", "*.bks.json"), ("JSON", "*.json")),
        )
        if not selected:
            return
        try:
            save_bks(selected, self.instance, solution)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to save BKS", str(exc))
            return
        self._append_status(f"Saved BKS: {selected}")

    def _build_plot(self):
        frame = ttk.Frame(self, padding=(0, 8, 8, 8))
        frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.figure = Figure(figsize=(10, 7), constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._empty_plot("Run a solver or load a BKS to display a solution")

    def _empty_plot(self, text):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(.5, .5, text, ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        self.canvas.draw_idle()

    def _read_arguments(self):
        kwargs = {}
        casts = {key: cast for key, _label, _default, cast in PARAMETERS[self.algorithm.get()]}
        for key, variable in self.param_vars.items():
            value = variable.get().strip()
            if value:
                kwargs[key] = casts[key](value)
        if self.algorithm.get() not in (*KNAPSACK_MODELS, "Tabu Search", "Exact Benders", "Integrated Search", "Sandwich Search", "Ghost Sandwich", "Persistent Search"):
            kwargs["capture_population"] = self.show_population.get()
        if self.algorithm.get() in ("Anchor-Repair SA", "MLX Genetic Algorithm"):
            kwargs["allow_unassigned"] = self.allow_unassigned.get()
        if self.algorithm.get() == "Anchor-Repair SA":
            schedule = ANCHOR_SCHEDULES[self.anchor_schedule.get()]
            if schedule:
                if not kwargs["allow_unassigned"]:
                    raise ValueError("Enable Allow truck 0 for timed AnchorSA, or choose Manual / cooperative")
                kwargs.update(schedule=schedule, population_size=1, cotrans_probability=0.)
        if self.algorithm.get() in FORCE_SA_MODES:
            kwargs["force_acceptance"] = FORCE_SA_MODES[self.algorithm.get()]
            kwargs["absolute_backend"] = "mlx"
        kwargs["seed"] = int(self.seed.get()) if self.seed.get().strip() else None
        kwargs["time_limit"] = float(self.time_limit.get()) if self.time_limit.get().strip() else None
        if self.algorithm.get() in ("Integrated Search", "Sandwich Search", "Ghost Sandwich", "Persistent Search", "Cooperative Persistent Search") and kwargs["time_limit"] is None:
            kwargs["time_limit"] = 300.0
        if self.algorithm.get() in KNAPSACK_MODELS:
            kwargs["seed"] = 0
            if kwargs["time_limit"] is None:
                kwargs["time_limit"] = 3600.
        return int(self.trucks.get()), float(self.gamma.get()), kwargs

    def _start(self):
        if self.control_notebook.select() == str(self.bounds_panel):
            self.bounds_panel.start()
            return
        if self.control_notebook.select() == str(self.heuristics_tab):
            self._start_heuristics()
            return
        if self.running or self.population_frames:
            return
        try:
            trucks, gamma, kwargs = self._read_arguments()
            if trucks < 1:
                raise ValueError("Trucks must be positive")
        except ValueError as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return
        try:
            instance = load_instance(self.instance_path.get(), m=trucks, gamma=gamma)
            instance["allow_rotations"] = self.allow_rotations.get()
            if self.algorithm.get() in KNAPSACK_MODELS:
                prepare_search(instance, kwargs["time_limit"])
            self.instance = instance
        except (OSError, ValueError) as exc:
            messagebox.showerror("Invalid instance", str(exc))
            return
        self.current_solution = None
        algorithm = self.algorithm.get()
        solver = {**dict.fromkeys(KNAPSACK_MODELS, run_search),
                  "Persistent Search": persistent_search,
                  "Cooperative Persistent Search": population_persistent_search,
                  "Integrated Search": integrated_search,
                  "Sandwich Search": sandwich_search,
                  "Ghost Sandwich": ghost_sandwich_search,
                  "Exact Benders": exact_benders,
                  "Genetic Algorithm": genetic_algorithm,
                  "MLX Genetic Algorithm": mlx_genetic_algorithm,
                  "Historical C GA": historical_genetic_algorithm,
                  "Historical Hybrid GA": historical_hybrid_ga,
                  "Simulated Annealing": simulated_annealing,
                  **{name: simulated_annealing for name in FORCE_SA_MODES},
                  "Anchor-Repair SA": anchor_repair_simulated_annealing,
                  "VLSI Blend SA": vlsi_blend_simulated_annealing,
                  "Tabu Search": tabu_search}[algorithm]
        self.running = True
        self.unassigned_checkbox.configure(state="disabled")
        self.population_checkbox.configure(state="disabled")
        self.stop_event = threading.Event()
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._clear_status()
        label = f"{algorithm} · {self.anchor_schedule.get()}" if algorithm == "Anchor-Repair SA" else algorithm
        self._append_status(f"Running {label}…")
        self.control_notebook.select(self.progress_tab)
        self.temperature_updates = None
        if algorithm in KNAPSACK_MODELS:
            def search():
                try:
                    result = solver(self.instance, KNAPSACK_MODELS[algorithm], kwargs["time_limit"],
                                    self.stop_event, lambda event: self.events.put(("knapsack", event)))
                    self.events.put(("done", result) if result is not None else ("cancelled", None))
                except Exception as exc:
                    self.events.put(("error", exc))

            # Let the thread reap its subprocess on Stop or window close.
            threading.Thread(target=search, daemon=False).start()
            return
        if not kwargs.get("schedule") and algorithm in (*SA_TEMPERATURE_METHODS, *PERSISTENT_TEMPERATURE_METHODS):
            initial_temperature = kwargs.get("initial_temperature")
            if initial_temperature is None:
                scale = .002 if algorithm in PERSISTENT_TEMPERATURE_METHODS else .05
                initial_temperature = max(1.0, sum(self.instance["revenues"].values()) * scale)
                if algorithm in SA_TEMPERATURE_METHODS:
                    kwargs["initial_temperature"] = initial_temperature
            self.temperature_updates = queue.SimpleQueue()
            if self.temperature_scale is not None:
                self.temperature_scale.configure(to=initial_temperature,
                                                 state="normal")
                self.temperature_value.set(initial_temperature)
                self.temperature_label.set(f"Temperature: {initial_temperature:.6g}")

            def read_temperature_update():
                latest = None
                try:
                    while True:
                        latest = self.temperature_updates.get_nowait()
                except queue.Empty:
                    return latest

            kwargs["temperature_control"] = read_temperature_update
        from gui_progress import SnapshotPublisher
        publish_snapshot = SnapshotPublisher(self.events)

        kwargs["progress_callback"] = publish_snapshot
        if algorithm not in ("Integrated Search", "Sandwich Search", "Ghost Sandwich", "Persistent Search", "Cooperative Persistent Search"):
            kwargs.setdefault("progress_interval", 100)
        kwargs["stop_callback"] = self.stop_event.is_set

        def work():
            try:
                result = solver(self.instance, **kwargs)
                self.events.put(("done", result))
            except Exception as exc:  # Transfer errors to Tk's main thread.
                self.events.put(("error", exc))

        threading.Thread(target=work, daemon=True).start()

    def _stop(self):
        if not self.running or self.stop_event.is_set():
            return
        self.stop_event.set()
        self.stop_button.configure(state="disabled")
        self._append_status("Stopping…")

    def _finish_display(self):
        self.display_done = False
        self.running = False
        self.heuristics_running = False
        self.unassigned_checkbox.configure(state="normal" if
            self.algorithm.get() in ("Anchor-Repair SA", "MLX Genetic Algorithm") else "disabled")
        self.run_button.configure(state="normal")
        self.heuristic_run_button.configure(state="normal")
        self.heuristic_all_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.population_checkbox.configure(
            state="disabled" if self.algorithm.get() in (*KNAPSACK_MODELS, "Tabu Search", "Exact Benders", "Integrated Search", "Sandwich Search", "Ghost Sandwich", "Persistent Search") else "normal")
        if self.temperature_scale is not None:
            self.temperature_scale.configure(state="disabled")
        self._append_status("Stopped" if self.stop_event.is_set() else "Finished")

    def _display_population_frame(self):
        if self.stop_event.is_set() and len(self.population_frames) > 1:
            best = self.population_frames[-1]
            self.population_frames.clear()
            self.population_frames.append(best)
        solution, heading = self.population_frames.popleft()
        self._draw_solution(solution, heading)
        if not self.population_frames:
            if self.population_ack is not None:
                self.population_ack.set()
                self.population_ack = None
            if self.display_done:
                self._finish_display()

    def _poll_events(self):
        if self.population_frames:
            self._display_population_frame()
            self.after(150, self._poll_events)
            return
        latest = None
        rendered = None
        heading = "Current population best"
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "knapsack":
                    lb, ub = payload["lower_bound"], payload["upper_bound"]
                    self._append_status(f"{payload['elapsed']:.1f}s  {payload['event']}  "
                                        f"LB {lb:,}  UB {ub:,}  gap {(ub-lb)/max(1,lb):.2%}")
                elif kind == "cancelled":
                    self._finish_display()
                elif kind == "heuristic_status":
                    self.heuristic_status.set(payload)
                elif kind == "heuristic_result":
                    instance, name, result, error = payload
                    values = ((name, f"{result.objective:.2f}", f"{result.revenue:.2f}",
                               f"{result.travel_cost:.2f}", len(result.served),
                               f"{result.elapsed_seconds:.3f}") if result is not None
                              else (name, "Unavailable", "", "", "", ""))
                    row = self.heuristic_table.insert("", "end", values=values)
                    self.heuristic_results[row] = payload
                    self._append_status(f"{name}: {error}" if error else
                                        f"{name}: objective {result.objective:.2f}")
                    if not self.heuristic_table.selection():
                        self.heuristic_table.selection_set(row)
                elif kind == "heuristics_done":
                    self._finish_display()
                    self.heuristic_status.set("Stopped. Select a result to inspect it." if self.stop_event.is_set()
                                              else "Finished. Select a result to inspect it.")
                elif kind == "solution":
                    latest, rendered = payload
                    break
                elif kind == "status":
                    self._record_progress(payload)
                elif kind == "latest_status":
                    status = payload.take_status()
                    if status is not None:
                        self._record_progress(status)
                elif kind == "done":
                    latest = payload
                    heading = ("Best feasible packing found" if latest.best_feasible_solution is not None
                               else "Best solution found overall")
                    if latest.solver_status is not None:
                        heading = ("Proven optimal solution" if latest.solver_status == "OPTIMAL"
                                   else "Exact search incumbent — optimality not proved")
                    self.display_done = True
                    break
                else:
                    self._finish_display()
                    self._append_status("Failed")
                    messagebox.showerror("Solver error", str(payload))
        except queue.Empty:
            pass
        if latest is not None:
            members = latest.population_members
            if members and not self.stop_event.is_set():
                for index, member in enumerate(members, 1):
                    label = member.population_label or f"Population member {index}/{len(members)}"
                    frame = replace(member, search_steps=latest.search_steps,
                                    temperature=latest.temperature, population_members=())
                    self.population_frames.append((frame, label))
                self.population_frames.append((replace(latest, population_members=()), heading))
                self.population_ack = rendered
                self._display_population_frame()
            else:
                self._draw_solution(latest, heading)
                if rendered is not None:
                    rendered.set()
                if self.display_done:
                    self._finish_display()
        self.after(150 if self.population_frames else 100, self._poll_events)

    def _draw_solution(self, solution, heading="Current search state"):
        self.current_solution = solution
        self.figure.clear()
        if solution.is_feasible is not None:
            heading += " — feasible" if solution.is_feasible else " — INFEASIBLE"
            if not solution.is_feasible and solution.constraint_violation is not None:
                heading += f", violation {solution.constraint_violation:.6g}"
        used = [k for k, packed in solution.packing.items() if packed]
        columns = max(1, len(used))
        route_ax = self.figure.add_subplot(2, columns, (1, columns))
        coords = self.instance["coords"]
        customer_colors = colormaps["tab20"]
        route_ax.scatter([coords[0][0]], [coords[0][1]], c="black", marker="s",
                         s=55, zorder=4, label="Depot")
        customer_ids = [i for i in coords if i != 0]
        route_ax.scatter([coords[i][0] for i in customer_ids],
                         [coords[i][1] for i in customer_ids],
                         c=[customer_colors((i - 1) % 20) for i in customer_ids],
                         edgecolors="black", linewidths=.35, s=38, zorder=4)
        for customer, (x, y) in coords.items():
            route_ax.annotate(str(customer), (x, y), xytext=(3, 3), textcoords="offset points")
        colors = colormaps["tab10"]
        for k, route in solution.routes.items():
            if len(route) > 1:
                route_ax.plot([coords[i][0] for i in route], [coords[i][1] for i in route],
                              color=colors((k - 1) % 10), label=f"Truck {k}", zorder=2)
        known = self.instance.get("known_optimal_cost")
        gap = (f", routing gap {(solution.travel_cost / known - 1) * 100:.1f}%"
               if known and len(solution.served) == self.instance["n"] else "")
        proof = (f"\n{solution.solver_status}: upper bound {solution.objective_upper_bound:.2f}, "
                 f"gap {solution.relative_gap:.2%}" if solution.solver_status is not None else "")
        route_ax.set_title(f"{heading}: {solution.objective:.2f}  "
                           f"(revenue {solution.revenue:.2f}, travel {solution.travel_cost:.2f}{gap}){proof}")
        route_ax.set_aspect("equal", adjustable="datalim")
        if used:
            route_ax.legend(loc="best")
        for column, k in enumerate(used, 1):
            ax = self.figure.add_subplot(2, columns, columns + column, projection="3d")
            L, W, H = self.instance["vehicles"][k]
            for p in solution.packing[k]:
                color = customer_colors((p.customer - 1) % 20)
                poly = Poly3DCollection(_box_faces(p.position, p.dims), facecolor=color,
                                        edgecolor="black", linewidth=.4, alpha=.55)
                ax.add_collection3d(poly)
                ax.text(*(p.position[a] + p.dims[a] / 2 for a in range(3)), str(p.customer))
            weights = self.instance.get("weights", {})
            load = sum(weights.get(p.customer, 0) for p in solution.packing[k])
            capacity = self.instance.get("weight_capacity")
            load_text = f"\nWeight {load:g}/{capacity:g}" if capacity is not None else ""
            limits = [(0, L), (0, W), (0, H)]
            if solution.is_feasible is not None:
                ax.add_collection3d(Poly3DCollection(_box_faces((0, 0, 0), (L, W, H)),
                    facecolor=(0, 0, 0, 0), edgecolor="gray", linewidth=1))
                limits = [(min(0, *(p.position[a] for p in solution.packing[k])),
                           max(size, *(p.position[a] + p.dims[a] for p in solution.packing[k])))
                          for a, size in enumerate((L, W, H))]
            ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2],
                   title=f"Truck {k} packing{load_text}",
                   xlabel="x", ylabel="y", zlabel="z")
            ax.set_box_aspect((L, W, H))
        if not used:
            route_ax.text(.5, .05, "No profitable feasible customers yet",
                          transform=route_ax.transAxes, ha="center")
        self._record_progress(solution)
        # A synchronous draw is required so the worker's checkpoint
        # acknowledgement means the frame is genuinely visible.
        self.canvas.draw()

    def _record_progress(self, solution):
        progress = f"Step {solution.search_steps:,}"
        if solution.solver_status is not None:
            progress += (f"; {solution.solver_status}; upper bound {solution.objective_upper_bound:.2f}"
                         f"; gap {solution.relative_gap:.2%}; packing cuts {solution.benders_cuts}"
                         f"; elapsed {solution.elapsed_seconds:.1f}s")
        if solution.is_feasible is not None:
            progress += "; feasible" if solution.is_feasible else "; INFEASIBLE"
            # Feasibility does not imply that optional diagnostics were measured.
            if solution.constraint_violation is not None:
                progress += f"; violation {solution.constraint_violation:.6g}"
            components = [f"{name} {value:.4g}" for name, value in (
                ("overlap", solution.overlap_violation),
                ("boundary", solution.boundary_violation),
                ("capacity", solution.capacity_violation)) if value is not None]
            if components:
                progress += " (" + ", ".join(components) + ")"
        if solution.overlap_box_count is not None:
            progress += f"; overlapping boxes {solution.overlap_box_count}/{len(solution.served)}"
        if solution.recovery_source_overlap is not None:
            count, selected, volume = solution.recovery_source_overlap
            progress += (f"; block recovery source: overlapping boxes {count}/{selected}"
                         f", overlap volume {volume:.4g}")
        if solution.population_feasible_count is not None:
            progress += f"; feasible members {solution.population_feasible_count}/{solution.population_size}"
        if solution.initial_feasible_revenue is not None:
            progress += f"; initial feasible revenue {solution.initial_feasible_revenue:.2f}"
        if solution.temperature is not None:
            progress += f"; temperature {solution.temperature:.6g}"
            if self.temperature_scale is not None:
                self.temperature_scale.configure(to=max(float(self.temperature_scale.cget("to")),
                                                        solution.temperature * 2, 1.))
                self.temperature_value.set(solution.temperature)
                self.temperature_label.set(f"Temperature: {solution.temperature:.6g}")
        if solution.population_unique is not None:
            low, high = solution.population_served_range
            progress += (f"; population diversity {solution.population_unique}; "
                         f"served range {low}–{high}")
        if solution.population_average_objective is not None:
            progress += f"; average profit {solution.population_average_objective:.2f}"
        if solution.absolute_backend is not None:
            progress += f"; absolute backend {solution.absolute_backend}"
        if solution.acceptance_rate is not None:
            progress += f"; acceptance {solution.acceptance_rate:.1%}"
        if solution.mutation_rate is not None:
            progress += f"; mutation {solution.mutation_rate:.3g}"
        if solution.heuristic_mutation_rate is not None:
            progress += f"; heuristic mutation {solution.heuristic_mutation_rate:.3g}"
        if solution.sa_dispatch is not None:
            progress += f"; dispatch {solution.sa_dispatch}"
        if solution.best_feasible_solution is not None:
            feasible = solution.best_feasible_solution
            progress += f"; best feasible {feasible.objective:.2f} ({len(feasible.served)} items)"
            if feasible.archive_recovered:
                progress += " [recovered subset]"
        if solution.best_penalized_solution is not None:
            progress += f"; best penalized {solution.best_penalized_solution.objective:.2f}"
        if solution.penalized_energy is not None:
            progress += f"; GPU energy {solution.penalized_energy:.2f}"
        self._append_status(f"{progress}; objective {solution.objective:.2f}; "
                            f"served {len(solution.served)}")


if __name__ == "__main__":
    SolverGUI().mainloop()
