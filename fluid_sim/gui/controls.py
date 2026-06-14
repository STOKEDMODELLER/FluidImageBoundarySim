"""
Control panel for simulation parameters and controls.
"""
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Callable, Optional, Dict, Any


class ControlPanel(ttk.Frame):
    """Control panel for simulation parameters."""
    
    def __init__(self, parent, config, 
                 on_parameter_change: Callable[[str, Any], None],
                 on_start_stop: Callable[[], None],
                 on_reset: Callable[[], None],
                 on_step: Callable[[], None],
                 on_load_obstacle: Callable[[], None]):
        """
        Initialize control panel.
        
        Args:
            parent: Parent widget
            config: Configuration object
            on_parameter_change: Callback for parameter changes
            on_start_stop: Callback for start/stop button
            on_reset: Callback for reset button
            on_step: Callback for step button
            on_load_obstacle: Callback for load obstacle button
        """
        super().__init__(parent, width=300)
        
        self.config = config
        self.on_parameter_change = on_parameter_change
        self.on_start_stop = on_start_stop
        self.on_reset = on_reset
        self.on_step = on_step
        self.on_load_obstacle = on_load_obstacle
        
        # Track variables
        self.variables = {}
        self.is_running = False
        
        # Setup GUI
        self._setup_gui()
        
    def _setup_gui(self):
        """Setup the control panel GUI."""
        # Main container with scrollbar
        canvas = tk.Canvas(self)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Create control sections
        self._create_simulation_controls(scrollable_frame)
        self._create_grid_parameters(scrollable_frame)
        self._create_physical_parameters(scrollable_frame)
        self._create_simulation_parameters(scrollable_frame)
        self._create_obstacle_parameters(scrollable_frame)
        self._create_diagnostics_section(scrollable_frame)
        
        # Bind mousewheel to canvas
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
    def _create_simulation_controls(self, parent):
        """Create simulation control buttons."""
        controls_frame = ttk.LabelFrame(parent, text="Simulation Controls", padding=10)
        controls_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Start/Stop button
        self.start_stop_var = tk.StringVar(value="Start")
        self.start_stop_btn = ttk.Button(
            controls_frame, 
            textvariable=self.start_stop_var,
            command=self.on_start_stop
        )
        self.start_stop_btn.pack(fill=tk.X, pady=2)
        
        # Step button
        self.step_btn = ttk.Button(
            controls_frame, 
            text="Single Step",
            command=self.on_step
        )
        self.step_btn.pack(fill=tk.X, pady=2)
        
        # Reset button
        reset_btn = ttk.Button(
            controls_frame, 
            text="Reset",
            command=self.on_reset
        )
        reset_btn.pack(fill=tk.X, pady=2)
        
        # Load obstacle button
        load_btn = ttk.Button(
            controls_frame, 
            text="Load Obstacle Mask",
            command=self.on_load_obstacle
        )
        load_btn.pack(fill=tk.X, pady=2)
        
    def _create_grid_parameters(self, parent):
        """Create grid parameter controls."""
        grid_frame = ttk.LabelFrame(parent, text="Grid Parameters", padding=10)
        grid_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Grid size X
        self._create_parameter_control(
            grid_frame, "nx", "Grid Size X:", 
            self.config.nx, 50, 500, int
        )
        
        # Grid size Y
        self._create_parameter_control(
            grid_frame, "ny", "Grid Size Y:", 
            self.config.ny, 50, 300, int
        )
        
    def _create_physical_parameters(self, parent):
        """Create physical parameter controls."""
        phys_frame = ttk.LabelFrame(parent, text="Physical Parameters", padding=10)
        phys_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Reynolds number
        self._create_parameter_control(
            phys_frame, "reynolds", "Reynolds Number:", 
            self.config.reynolds, 10.0, 1000.0, float
        )
        
        # Flow speed
        self._create_parameter_control(
            phys_frame, "flow_speed", "Flow Speed (m/s):", 
            self.config.flow_speed, 0.01, 0.2, float
        )
        
    def _create_simulation_parameters(self, parent):
        """Create simulation parameter controls."""
        sim_frame = ttk.LabelFrame(parent, text="Simulation Parameters", padding=10)
        sim_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Max iterations
        self._create_parameter_control(
            sim_frame, "max_iterations", "Max Iterations:", 
            self.config.max_iterations, 100, 50000, int
        )
        
        # Omega (optional)
        omega_frame = ttk.Frame(sim_frame)
        omega_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(omega_frame, text="Omega (auto if empty):").pack(anchor=tk.W)
        
        self.variables["omega"] = tk.StringVar(
            value=str(self.config.omega) if self.config.omega else ""
        )
        omega_entry = ttk.Entry(omega_frame, textvariable=self.variables["omega"])
        omega_entry.pack(fill=tk.X)
        omega_entry.bind('<Return>', lambda e: self._on_omega_change())
        omega_entry.bind('<FocusOut>', lambda e: self._on_omega_change())
        
    def _create_obstacle_parameters(self, parent):
        """Create obstacle parameter controls."""
        obs_frame = ttk.LabelFrame(parent, text="Obstacle Parameters", padding=10)
        obs_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Obstacle center X
        self._create_parameter_control(
            obs_frame, "obstacle_cx", "Center X:", 
            self.config.obstacle_cx, 10.0, 240.0, float
        )
        
        # Obstacle center Y
        self._create_parameter_control(
            obs_frame, "obstacle_cy", "Center Y:", 
            self.config.obstacle_cy, 10.0, 110.0, float
        )
        
        # Obstacle radius
        self._create_parameter_control(
            obs_frame, "obstacle_r", "Radius:", 
            self.config.obstacle_r, 5.0, 50.0, float
        )
        
    def _create_diagnostics_section(self, parent):
        """Create diagnostics display section."""
        diag_frame = ttk.LabelFrame(parent, text="Diagnostics", padding=10)
        diag_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Diagnostics labels
        self.diag_labels = {}
        
        diag_items = [
            ("time_step", "Time Step:"),
            ("max_velocity", "Max Velocity:"),
            ("max_pressure", "Max Pressure:"),
            ("mach_number", "Mach Number:"),
            ("is_stable", "Stable:"),
            ("reynolds_estimate", "Est. Reynolds:")
        ]
        
        for key, label in diag_items:
            frame = ttk.Frame(diag_frame)
            frame.pack(fill=tk.X, pady=1)
            
            ttk.Label(frame, text=label).pack(side=tk.LEFT)
            self.diag_labels[key] = ttk.Label(frame, text="N/A")
            self.diag_labels[key].pack(side=tk.RIGHT)
            
    def _create_parameter_control(self, parent, param_name: str, label: str, 
                                 initial_value, min_val, max_val, value_type):
        """Create a parameter control widget."""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(frame, text=label).pack(anchor=tk.W)
        
        # Create variable
        if value_type == int:
            self.variables[param_name] = tk.IntVar(value=initial_value)
        else:
            self.variables[param_name] = tk.DoubleVar(value=initial_value)
            
        # Create scale
        scale = ttk.Scale(
            frame, 
            from_=min_val, 
            to=max_val,
            variable=self.variables[param_name],
            command=lambda v, p=param_name: self._on_scale_change(p, v)
        )
        scale.pack(fill=tk.X)
        
        # Create entry
        entry = ttk.Entry(frame, textvariable=self.variables[param_name], width=10)
        entry.pack()
        entry.bind('<Return>', lambda e, p=param_name: self._on_entry_change(p))
        entry.bind('<FocusOut>', lambda e, p=param_name: self._on_entry_change(p))
        
    def _on_scale_change(self, param_name: str, value: str):
        """Handle scale value changes."""
        try:
            if param_name in ["nx", "ny", "max_iterations"]:
                val = int(float(value))
            else:
                val = float(value)
            self.on_parameter_change(param_name, val)
        except ValueError:
            pass
            
    def _on_entry_change(self, param_name: str):
        """Handle entry value changes."""
        try:
            var = self.variables[param_name]
            if param_name in ["nx", "ny", "max_iterations"]:
                val = var.get()
            else:
                val = var.get()
            self.on_parameter_change(param_name, val)
        except (ValueError, tk.TclError):
            pass
            
    def _on_omega_change(self):
        """Handle omega parameter change."""
        try:
            omega_str = self.variables["omega"].get().strip()
            if omega_str:
                omega_val = float(omega_str)
                if 0 < omega_val < 2:
                    self.on_parameter_change("omega", omega_val)
                else:
                    messagebox.showwarning("Warning", "Omega must be between 0 and 2")
            else:
                self.on_parameter_change("omega", None)
        except ValueError:
            messagebox.showerror("Error", "Invalid omega value")
            
    def set_running(self, running: bool):
        """Update GUI state based on simulation running status."""
        self.is_running = running
        
        if running:
            self.start_stop_var.set("Stop")
            self.step_btn.config(state=tk.DISABLED)
        else:
            self.start_stop_var.set("Start")
            self.step_btn.config(state=tk.NORMAL)
            
    def update_diagnostics(self, diagnostics: Dict[str, Any]):
        """Update diagnostics display."""
        for key, label in self.diag_labels.items():
            if key in diagnostics:
                value = diagnostics[key]
                if isinstance(value, float):
                    if key in ["max_velocity", "max_pressure", "mach_number"]:
                        text = f"{value:.6f}"
                    else:
                        text = f"{value:.2f}"
                elif isinstance(value, bool):
                    text = "Yes" if value else "No"
                else:
                    text = str(value)
                label.config(text=text)
                
    def update_config(self, config):
        """Update control panel with new configuration."""
        self.config = config
        
        # Update all variables
        for param_name, var in self.variables.items():
            if hasattr(config, param_name):
                value = getattr(config, param_name)
                if param_name == "omega":
                    var.set(str(value) if value is not None else "")
                else:
                    var.set(value)