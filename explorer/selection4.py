"""Independent instrument rankings; heuristic descriptors remain distinct from rarity."""
import math
from .selection3 import objectives as previous,empirical_tail


def objectives(component,estimates,enabled=('scientific','geometric','artistic')):
    result=previous(component,estimates,enabled);area=component['area'];weight=math.log1p(area)
    if 'geometric' in enabled:
        for field in ('symmetry','circularity','linearity'):
            value=component.get(field)
            if value is not None:result.append(('descriptor/'+field,(float(value)*weight,area,float(value))))
        if 'line' in component['categories']:result.append(('descriptor/connected_line_length',(area,component['linearity'])))
    if 'artistic' in enabled:result.append(('artistic/heuristic',(component['artistic_score'],area)))
    return result
