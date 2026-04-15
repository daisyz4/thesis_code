"""
greenshields.py

GreenshieldsModel implements the Greenshields linear speed-density relationship:
v(k) = v_f * (1 - k / k_j)
q(k) = k * v(k) = v_f * k - (v_f/k_j) * k^2

Where:
- v_f: free-flow speed (km/h)
- k_j: jam density (vehicles per km per lane)
- k: density (vehicles per km per lane)
- v: speed (km/h)
- q: flow (vehicles per hour per lane)
"""
import numpy as np


class GreenshieldsModel:
    def __init__(self, free_flow_speed_kmh=40.0, jam_density_vpkm=130.0):
        """
        Initialize Greenshields model.
        
        Args:
            free_flow_speed_kmh: Free-flow speed in km/h (v_f)
            jam_density_vpkm: Jam density in vehicles per km per lane (k_j)
        """
        self.vf = float(free_flow_speed_kmh)
        self.kj = float(jam_density_vpkm)

    def speed(self, k, vf=None, kj=None):
        """
        Compute speed from density using Greenshields model.
        
        Args:
            k: Density in vehicles per km per lane
            vf: Free-flow speed (overrides model default if provided)
            kj: Jam density (overrides model default if provided)
            
        Returns:
            Speed in km/h
        """
        vf = vf if vf is not None else self.vf
        kj = kj if kj is not None else self.kj
        return vf * (1 - k / kj)

    def density_from_flow(self, q, branch='low', vf=None, kj=None):
        """
        Solve for density given flow using the quadratic relationship.
        q = v_f * k - (v_f/k_j) * k^2
        
        Rearranging: -(v_f/k_j) * k^2 + v_f * k - q = 0
        
        Args:
            q: Flow in vehicles per hour per lane
            branch: 'low' for uncongested branch, 'high' for congested branch
            vf: Free-flow speed (overrides model default if provided)
            kj: Jam density (overrides model default if provided)
            
        Returns:
            Density in vehicles per km per lane
        """
        vf = vf if vf is not None else self.vf
        kj = kj if kj is not None else self.kj
        
        # handle invalid inputs
        if vf <= 0 or kj <= 0 or np.isnan(vf) or np.isnan(kj) or np.isinf(vf) or np.isinf(kj):
            return np.nan
        
        # solve equation
        # invalid flow
        if np.isnan(q) or np.isinf(q) or q < 0:
            return None
        
        # a*k^2 + b*k + c = 0, where a = -v_f/k_j, b = v_f, c = -q
        a = -vf / kj
        b = vf
        c = -q
        
        # check if a is effectively zero (linear case)
        if abs(a) < 1e-10:
            # linear equation: b*k - q = 0
            if abs(b) < 1e-10:
                return None
            else:
                k = q / b
                if 0 <= k <= kj * 1.0001:
                    return k
                else:
                    return None
        
        # solve quadratic equation
        discriminant = b**2 - 4*a*c
        
        # no real solution
        if discriminant < 0:
            return None
        # two roots
        else:
            sqrt_disc = np.sqrt(discriminant)
            denominator = 2 * a
            
            # check for division by zero
            if abs(denominator) < 1e-10:
                return None
            
            k1 = (-b + sqrt_disc) / denominator
            k2 = (-b - sqrt_disc) / denominator
            
            # filter to physical range [0, k_j]
            roots = [k for k in [k1, k2] if not np.isnan(k) and not np.isinf(k) and 0 <= k <= kj * 1.0001]
            
            # return correct root
            if not roots:
                return None
            elif branch == 'low':
                return min(roots)
            else:
                return max(roots)
