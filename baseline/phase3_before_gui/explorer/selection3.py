"""Independent selection objectives; geometry/art scores are not probabilities."""
import math
from .stats3 import size_bin


def objectives(component,estimates,enabled=('scientific','geometric','artistic')):
    group=size_bin(component['area']);out=[]
    if 'scientific' in enabled:
        out.append(('scientific/size/'+str(group),(-estimates['log10_per_image_probability_upper'],component['area'])))
        out.append(('scientific/coherence/'+str(group),(-estimates['log10_size_and_colour_range_probability_upper'],
                    -component['max_rgb_range'],-component['mean_colour_variance'])))
    if 'geometric' in enabled:
        for category in component['categories']:
            out.append(('geometric/'+category,(component['geometric_significance'],component['area'],component['geometric_order'])))
    return out


def empirical_tail(component,snapshot,tolerance,model):
    if not snapshot:return None
    data=snapshot['populations'].get(str(tolerance))
    if not data:return dict(available=False,reason='No matching tolerance in frozen calibration')
    for key in ('width','height','min_area','max_points','canonical_limit','bbox_limit','generator','fingerprint','observation_model','statistics_version'):
        if data['model'].get(key)!=model.get(key):return dict(available=False,reason='Calibration model mismatch: '+key)
    coverage={metric:evaluated for metric,eligible,evaluated in data['coverage']}
    n=coverage.get('geometric_significance',0)
    if n<200:return dict(available=False,reason='Fewer than 200 evaluated calibration components')
    value=min(31,max(0,int(component['geometric_significance']/math.log1p(model['width']*model['height'])*32)))
    count=sum(count for metric,bin_value,count in data['hist'] if metric=='geometric_significance' and int(bin_value)>=value)
    return dict(available=True,calibration=snapshot['id'],tail_components=count,evaluated=n,
                empirical_component_tail_estimate=(count+1)/(n+1),bin_lower_index=value,
                qualification='Held-out component-frequency estimate with add-one smoothing; overlaps and selection prevent interpreting this as a calibrated familywise p-value')
