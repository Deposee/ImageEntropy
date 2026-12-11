"""Monotone connected-component tail bounds; descriptive shape expectations kept separate."""
import math
from functools import lru_cache
from .rarity import placement_count
from .geometry3 import variants

VERSION='connected-subset-tail-v3'


def whole_range_log10(area,r):
    """Exact iid probability that all three channel ranges of a fixed k-set are <=r."""
    if r>=255 or area<=1:return 0.
    r=max(0,int(r));ratio=((255-r)/(256-r))*(r/(r+1))**area
    return 3*(math.log10(256-r)+area*math.log10(r+1)+math.log1p(-ratio)/math.log(10)-area*math.log10(256))


@lru_cache(maxsize=2048)
def coherence_tail(area,r,width,height,families):
    values=[math.log10(placement_count(j,width,height))+whole_range_log10(j,r) for j in range(1,min(8,area)+1)]
    if area>8:values.append(math.log10(width*height)+(area-1)*math.log10(16)+whole_range_log10(area,r))
    return min(0,min(values)+math.log10(max(1,families)))


@lru_cache(maxsize=2048)
def tail(area,tolerance,width,height,families):
    n=width*height;log_q=3*math.log10(min(256,2*tolerance+1)/256)
    if area==n and tolerance==0:
        raw=-3*(n-1)*math.log10(256);bound=raw;method='exact uniform-frame event before multiple-comparison correction'
    else:
        raw=(math.log10(placement_count(area,width,height))+(area-1)*log_q if area<=8 else
             math.log10(n)+(area-1)*(math.log10(16)+log_q))
        # A maximal component of area >=k contains a connected j-subset for every j<=k.
        # This bounds the event AND expected number of maximal components >=k, not k-set counts.
        bounds=[math.log10(placement_count(j,width,height))+(j-1)*log_q for j in range(1,min(8,area)+1)]
        if area>8:
            step=math.log10(16)+log_q
            bounds.append(math.log10(n)+(area-1)*step if step<0 else math.log10(n)+8*step)
        bound=min(bounds);method='connected-subset envelope plus walk bound; conservative, monotone in area'
    return dict(model='iid uniform RGB; four-neighbour L-infinity edge graph',method=method,statistics_version=VERSION,
        log10_fixed_k_set_expectation_upper=raw,
        log10_maximal_component_tail_expectation_upper=bound,
        log10_maximal_tail_per_billion_images_upper=bound+9,
        log10_per_image_probability_upper=min(0,bound+math.log10(max(1,families))),
        family_count=families,exact_fixed_set_probability=tolerance==0,
        qualification='Model bound, not an empirically calibrated probability; no geometry/colour marginal multiplication')


def rarity(component,tolerance,width,height,families,fps=0):
    result=dict(tail(component['area'],tolerance,width,height,families))
    result['log10_size_and_colour_range_probability_upper']=coherence_tail(component['area'],component['max_rgb_range'],width,height,families)
    result['log10_fixed_set_whole_range_probability']=whole_range_log10(component['area'],component['max_rgb_range'])
    result['colour_range_method']='Exact fixed-set RGB range probability, union bound over connected placements/subsets; not multiplied by edge probability'
    if fps>0:result['log10_wait_seconds_lower_bound']=-result['log10_per_image_probability_upper']-math.log10(fps)
    points=component.get('fixed_shape')
    if points:
        count=sum(max(0,width-max(x for x,y in shape))*max(0,height-max(y for x,y in shape)) for shape in variants(points))
        log_q=3*math.log10(min(256,2*tolerance+1)/256)
        result['postselected_shape']=dict(valid_placements=count,
            log10_expected_qualifying_sets_upper=math.log10(max(1,count))+(component['area']-1)*log_q,
            exact_expectation=tolerance==0,
            interpretation='Descriptive for this prespecified shape; postselected among shapes, not a familywise geometry p-value')
    return result
