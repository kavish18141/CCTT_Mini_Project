"""
Cloud Environment Models
Defines Task (Cloudlet), VirtualMachine, and Datacenter classes
"""

import random
import numpy as np


class Task:
    """Represents a cloud task (cloudlet)"""
    def __init__(self, task_id, length, required_ram=512, required_bw=100):
        self.task_id = task_id
        self.length = length          # MI (Million Instructions)
        self.required_ram = required_ram  # MB
        self.required_bw = required_bw    # Mbps
        self.assigned_vm = None
        self.start_time = 0.0
        self.finish_time = 0.0
        self.execution_time = 0.0

    def __repr__(self):
        return f"Task(id={self.task_id}, len={self.length}MI)"


class VirtualMachine:
    """Represents a Virtual Machine"""
    def __init__(self, vm_id, mips, ram=2048, bw=1000, vm_type="standard"):
        self.vm_id = vm_id
        self.mips = mips         # Million Instructions Per Second
        self.ram = ram           # MB
        self.bw = bw             # Mbps
        self.vm_type = vm_type
        self.available_time = 0.0   # When the VM is free next
        self.energy_per_mips = self._set_energy()  # Watts per MIPS

    def _set_energy(self):
        energy_map = {"small": 0.05, "standard": 0.10, "large": 0.18, "xlarge": 0.30}
        return energy_map.get(self.vm_type, 0.10)

    def compute_time(self, task):
        return task.length / self.mips

    def __repr__(self):
        return f"VM(id={self.vm_id}, mips={self.mips}, type={self.vm_type})"


class Datacenter:
    """Cloud datacenter with heterogeneous VMs"""
    def __init__(self, name="DC1"):
        self.name = name
        self.vms = []
        self.tasks = []

    def add_vm(self, vm):
        self.vms.append(vm)

    def add_task(self, task):
        self.tasks.append(task)

    @staticmethod
    def generate_tasks(n_tasks, seed=42):
        random.seed(seed)
        tasks = []
        for i in range(n_tasks):
            length = random.randint(1000, 50000)
            ram = random.choice([256, 512, 1024])
            bw = random.randint(50, 500)
            tasks.append(Task(i, length, ram, bw))
        return tasks

    @staticmethod
    def generate_vms(n_vms, seed=42):
        random.seed(seed)
        vm_configs = [
            (500,  1024, 500,  "small"),
            (1000, 2048, 1000, "standard"),
            (2000, 4096, 2000, "large"),
            (4000, 8192, 4000, "xlarge"),
        ]
        vms = []
        for i in range(n_vms):
            cfg = vm_configs[i % len(vm_configs)]
            mips_jitter = cfg[0] + random.randint(-50, 50)
            vms.append(VirtualMachine(i, mips_jitter, cfg[1], cfg[2], cfg[3]))
        return vms
