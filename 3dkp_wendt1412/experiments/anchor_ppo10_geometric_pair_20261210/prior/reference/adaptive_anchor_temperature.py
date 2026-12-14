"""Population-decline cooling heuristic; not an equilibrium estimator."""
class PopulationDeclineCooling:
    def __init__(self, window=100, declines=3, factor=.8):
        if window < 1 or declines < 1 or not 0 < factor < 1:
            raise ValueError('Invalid population cooling parameters')
        self.window, self.declines, self.factor = window, declines, factor
        self.total = 0.; self.count = 0; self.previous = None; self.streak = 0
        self.windows = []

    def __call__(self, sweep, population_mean, temperature):
        self.total += population_mean; self.count += 1
        if self.count < self.window:
            return temperature
        average = self.total / self.count
        self.streak = self.streak + 1 if self.previous is not None and average < self.previous else 0
        cool = self.streak >= self.declines
        updated = temperature * self.factor if cool else temperature
        self.windows.append(dict(sweep=sweep, mean=average, previous_mean=self.previous,
                                 declining_windows=self.streak, cooled=cool,
                                 temperature_before=temperature, temperature_after=updated))
        # Start fresh after a temperature change: never compare different temperatures.
        self.previous = None if cool else average
        if cool: self.streak = 0
        self.total = 0.; self.count = 0
        return updated


class PopulationPlateauCooling:
    """Cool after windows fail to exceed the best mean at the current T."""
    def __init__(self, window=100, patience=3, factor=.8):
        if window < 1 or patience < 1 or not 0 < factor < 1:
            raise ValueError('Invalid population cooling parameters')
        self.window, self.patience, self.factor = window, patience, factor
        self.total = 0.; self.count = 0; self.best_mean = None; self.stale = 0
        self.windows = []

    def __call__(self, sweep, population_mean, temperature):
        self.total += population_mean; self.count += 1
        if self.count < self.window: return temperature
        average = self.total/self.count
        previous_best = self.best_mean
        if self.best_mean is None or average > self.best_mean:
            self.best_mean = average; self.stale = 0
        else: self.stale += 1
        cool = self.stale >= self.patience
        updated = temperature*self.factor if cool else temperature
        self.windows.append(dict(sweep=sweep,mean=average,previous_best_mean=previous_best,
            stale_windows=self.stale,cooled=cool,temperature_before=temperature,temperature_after=updated))
        if cool: self.best_mean = None; self.stale = 0
        self.total = 0.; self.count = 0
        return updated


class RevenueStagnation:
    """Strict best-revenue improvements reset a monotonic patience timer."""
    def __init__(self, patience=300, clock=None):
        import time
        self.clock = clock or time.monotonic
        self.patience = patience; self.best = None; self.last_improvement = self.clock()

    def observe(self, revenue):
        if self.best is None or revenue > self.best:
            self.best = revenue; self.last_improvement = self.clock()

    def expired(self):
        return self.clock()-self.last_improvement >= self.patience
