from pythonfmu import Fmi2Causality, Fmi2Slave, Real
class toy_vehicle(Fmi2Slave):
    """Toy FMI 2.0 stand-in: first-order speed lag plus a lumped battery. Not a GT-SUITE model."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.TargetSpd=0.0; self.PTC_FMU=0.0; self.grade_FMU=0.0
        self.VehicleSpeed=0.0; self.BatSoC=60.0; self.BatTemp=273.15; self.CoolantTemp=0.0
        for n in ("TargetSpd","PTC_FMU","grade_FMU"): self.register_variable(Real(n,causality=Fmi2Causality.input))
        for n in ("VehicleSpeed","BatSoC","BatTemp","CoolantTemp"): self.register_variable(Real(n,causality=Fmi2Causality.output))
    def do_step(self, t, dt):
        self.VehicleSpeed += dt/0.4*(self.TargetSpd-self.VehicleSpeed)
        self.CoolantTemp += dt*(3e-5*self.PTC_FMU-1e-3*self.CoolantTemp)
        self.BatTemp += dt*8e-4*(self.CoolantTemp-(self.BatTemp-273.15))
        self.BatSoC -= dt*(60*self.VehicleSpeed+self.PTC_FMU)/3600*1.4e-3
        return True
