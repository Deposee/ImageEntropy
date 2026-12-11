"""Conservative union bounds under iid uniform RGB; never heuristic probabilities."""
import math
from functools import lru_cache


@lru_cache(maxsize=8)
def fixed_shapes(size):
    """Translation-normalized fixed polyominoes for probability counting only."""
    if size==1:return (((0,0),),)
    result=set()
    for shape in fixed_shapes(size-1):
        for y,x in shape:
            for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
                points=set(shape)|{(y+dy,x+dx)}
                if len(points)!=size:continue
                top=min(y for y,x in points);left=min(x for y,x in points)
                result.add(tuple(sorted((y-top,x-left) for y,x in points)))
    return tuple(sorted(result))


def edge_probability(tolerance):
    """Exact marginal event for one fixed neighboring RGB pair."""
    return ((256*(2*tolerance+1)-tolerance*(tolerance+1))/65536)**3


@lru_cache(maxsize=128)
def placement_count(size,width,height):
    return sum(max(0,height-max(y for y,x in shape))*max(0,width-max(x for y,x in shape)) for shape in fixed_shapes(size))


def rarity(record,width,height,families,images_per_second=0):
    n=width*height;k=record['size'];t=record['tolerance']
    log_edge=3*math.log10(min(256,2*t+1)/256)
    line=record['category'].startswith('line')
    if k==n and t==0 and not line:
        log_expected=-3*(n-1)*math.log10(256)
        label='exact probability of a completely uniform RGB image'
    elif line or k<=8:
        placements=(height*max(0,width-k+1)+width*max(0,height-k+1)) if line else placement_count(k,width,height)
        log_expected=math.log10(max(1,placements))+(k-1)*log_edge
        label=('exact expected qualifying fixed-position sets; union probability upper' if t==0 else
               'upper bound; exact placement count and conditional spanning-tree edge bound')
    else:
        # A connected k-set has a spanning-tree walk of length 2(k-1).
        # There are <= N*4^(2(k-1)) such walks. Strongly overcounts shapes.
        log_expected=math.log10(2*n if line else n)+(k-1)*(log_edge+(0 if line else math.log10(16)))
        label='upper bound; fixed tree conditional edge bound and union bound over positions/shapes'
    searched=min(0,log_expected+math.log10(max(1,families)))
    return dict(model='iid uniform RGB bytes',method=label,rarity_version='union-v2-fixed-placements-through-8',
                fixed_spanning_tree_log10_probability_upper=(k-1)*log_edge,
                log10_expected_candidate_occurrences_upper=log_expected,
                log10_expected_per_billion_images_upper=log_expected+9,
                log10_per_image_familywise_probability_upper=searched,
                family_count=families,
                log10_wait_seconds_lower_bound=(-searched-math.log10(images_per_second)) if images_per_second>0 else None,
                note='Overlaps need no independence assumption for union bounds. Bounds may be loose. Waiting time is a lower bound, not a prediction.')
