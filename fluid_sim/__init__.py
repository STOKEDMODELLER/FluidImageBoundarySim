"""
FluidImageBoundarySim - A Lattice Boltzmann Method Fluid Simulation Package

This package provides a comprehensive fluid simulation framework using the
Lattice Boltzmann Method with GUI interface for parameter control and 
real-time visualization.
"""

__version__ = "2.1.0"
__author__ = "STOKEDMODELLER"
__description__ = "Lattice Boltzmann Method Fluid Simulation with GUI"

from .core import LBMSimulation, LatticeConstants
from .utils import ConfigManager

# Try to import GUI components (tkinter may be unavailable in headless
# environments such as CI, in which case the GUI is simply disabled).
try:
    from .gui import SimulationGUI
    __all__ = ['LBMSimulation', 'LatticeConstants', 'SimulationGUI', 'ConfigManager']
except ImportError:
    SimulationGUI = None
    __all__ = ['LBMSimulation', 'LatticeConstants', 'ConfigManager']