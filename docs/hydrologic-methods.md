# Flow direction upscaling and hydrologic evaluation in fdup

When a river crosses a coarse raster cell, it may enter from the north, bend east, receive a tributary, and leave through the southeast corner. A coarse D8 map has room for one downstream arrow. Choosing that arrow determines which cell receives the upstream drainage area of the entire coarse cell. A small change at a confluence can therefore affect the drainage area of a long reach downstream.

The three upscaling methods in fdup use different evidence to choose that arrow. **COTAT** follows the fine river downstream from a representative outlet. **NSA** looks for the strongest increase in drainage area between neighbouring cells. **DMM** uses the position of two drainage-area maxima on overlapping grids. The evaluators test whether river segments still connect, how much land drains to particular locations, where basin boundaries fall, and how the balance of compass directions changes across a region.

## What the rasters represent

A **flow direction** raster records a downstream neighbour for each routed cell. On a north-up map, fdup uses the Esri D8 convention (E = 1, SE = 2, S = 4, SW = 8, W = 16, NW = 32, N = 64, NE = 128). A value of 0 denotes a terminal cell, where routing stops. A value of 255 denotes missing coverage. A terminal cell can receive a large upstream area. Its presence in a coarse network can indicate a basin outlet, an internal depression, or a place where the upscaler could assign no onward route.

A **flow accumulation** raster records how much drains to each cell along those arrows. The package can sum either cell counts or cell areas, including the receiving cell itself. A fine pixel on a main stem can carry drainage from far outside its enclosing coarse cell. Its accumulation can therefore be much larger than the geographic area of that coarse cell. This is why the largest accumulation within a footprint is informative, and why summing all the accumulation values in that footprint would count much of the same upstream land repeatedly.

The **coarse-cell footprint** is the block of fine pixels beneath one coarse cell. A scale factor of 4 groups four columns and four rows. A factor of (4, 2) groups four columns and two rows. All three methods produce a coarse flow-direction raster. To obtain the area actually delivered by the coarse network, accumulate area again along its new arrows. The maximum fine accumulation used to choose an arrow and the area subsequently delivered to that coarse cell are two different measurements. [Flow accumulation](../fdup/utils/flowacc.py)

## COTAT and COTAT+

**Cell Outlet Tracing with an Area Threshold** uses both fine flow direction and fine flow accumulation. The inputs must describe the same pixels, with the same dimensions, grid registration, and coordinate reference system (CRS). COTAT first picks a representative fine pixel in each coarse cell. It then asks where the fine river passing through that pixel goes next. Choosing an outlet and choosing its receiving neighbour are separate decisions. [COTAT and COTAT+ in fdup](../fdup/upscalers/cotat.py)

### Choosing the representative outlet

Plain COTAT picks the fine pixel with the largest accumulation anywhere in the footprint. In a cell containing one through-going river, this is commonly near the downstream edge. An internal sink can also hold the maximum. Equal maxima resolve to the first in raster order, from top to bottom and left to right. Missing accumulation contributes zero. The plain selection uses the accumulation values across the footprint, so corresponding coverage of the direction and accumulation rasters matters near data gaps.

**COTAT+** changes the outlet decision when a minimum upstream flow path (*MUFP*) is supplied. Consider a large river that clips one corner of the cell while a smaller stream drains most of its interior. The river in the corner can have much greater total upstream area even though only a short stretch of it represents drainage within this cell. COTAT+ examines that local evidence as follows.

1. Find the largest-accumulation pixel among pixels with direction coverage. Identify the fine pixels whose arrows lead out through the coarse-cell boundary. If the maximum is not one of these exits, or there are no exits, retain the maximum.
2. Trace the fine pixels within the footprint to their exits. Count how many reach each exit. The exit serving the most **local pixels** is a fallback. This count can favour a different stream from the one with the greatest **total upstream accumulation**.
3. Examine the exits in descending order of total accumulation. From each exit, trace upstream within the footprint. At a junction, follow the inflowing branch with the largest accumulation. Measure the length of this in-cell route along the fine pixel centres.
4. Accept the first exit whose in-cell route is **strictly longer** than the MUFP. If the search reaches the fallback exit first, accept it even if its route is short. Thus a large river can keep its priority if it traverses enough of the footprint, while a brief corner crossing can lose priority to a locally more representative stream.

MUFP is a length in metres. On a geographic grid fdup uses row-dependent great-circle distances. On a projected grid it takes distances directly from the pixel spacing, so metre-based coordinates give the intended metre values. Omitting MUFP selects plain COTAT. Supplying zero activates the COTAT+ rules, including the strict length test. [Distance conventions](../fdup/_core/geodesy.py)

### Following the river to a receiving cell

Starting at the chosen outlet, COTAT follows the fine D8 arrows. It can cross a coarse boundary, follow a bend, or pass through a neighbouring cell. When the trace actually reaches a representative outlet, it subtracts the starting outlet's accumulation from the accumulation there. If the gain **exceeds** the area threshold, that outlet's coarse cell receives the flow. Crossing into a neighbour alone does not trigger acceptance.

For example, suppose the starting outlet has 100 km² upstream. The fine river reaches the east neighbour's outlet at 108 km², turns south, then reaches the southeast neighbour's outlet at 125 km². A threshold of 5 km² accepts the east neighbour. A threshold of 10 km² passes the first outlet and accepts the southeast neighbour. The threshold is an absolute gain in the input accumulation units. If the input counts fine pixels, a threshold of 10 requires a gain of more than ten fine pixels. The default threshold is zero.

The trace is local to the source cell and its eight neighbours. If the river reaches a sink, missing coverage, or the raster boundary, the coarse cell containing the last usable fine pixel becomes the receiver. If the next step would leave the three-by-three neighbourhood, the receiver is the cell just before that step. When that cell is the source itself, the output is terminal. A final local correction checks crossing diagonal links in two-by-two groups and redirects one link along a cell edge using the fine outlet accumulations. COTAT retains partial footprints along the bottom and right edges. A footprint entirely missing fine flow directions becomes NoData.

## NSA

The **Network Scaling Algorithm** needs only fine flow accumulation. It assigns each coarse cell the maximum valid fine accumulation in its footprint. It then compares this value with the maxima in the eight surrounding cells. For each valid neighbour, its score is the increase in maximum accumulation divided by the distance between the two coarse-cell centres. The neighbour with the greatest strictly positive score receives the flow. A cell with no higher neighbour becomes terminal, including a cell surrounded by equal maxima. A footprint with no valid accumulation becomes NoData. [NSA in fdup](../fdup/upscalers/nsa.py)

The distance adjustment affects which neighbour wins. Suppose a cell has a maximum of 100 km², the eastern neighbour has 130 km², and the southeastern neighbour has 140 km². On a square grid, let one cell width be the unit distance. The eastern gain is 30 per unit. The southeastern gain is 40 divided by √2, about 28.3 per unit. If all other neighbours have smaller gradients, the route goes east even though the southeast cell contains the larger river.

For equal scaling in both axes the distance weights are 1 for an edge neighbour and √2 for a diagonal. For unequal scaling, horizontal and vertical distances are proportional to the numbers of fine columns and rows, and diagonal distance follows from those two lengths. These are grid distances derived from the scale factors. NSA applies no latitude correction or correction for unequal physical dimensions of the original fine pixels. Equal positive gradients retain the first direction in the D8 order given above.

Every selected link goes to a strictly higher coarse maximum. A sequence of such links cannot loop back to its starting value, but it can end at a local maximum. The position of a fine river within the footprint and the fine arrows across its boundary play no part in the choice. Two closely spaced rivers on opposite sides of a divide may therefore appear connected if one supplies the strongest neighbouring gradient. NSA retains partial edge footprints and uses the available fine pixels in each.

## DMM

The **Double Maximum Method** also needs only fine flow accumulation. It uses two sets of coarse footprints of identical size. Grid A is the output grid. Grid B is offset by half a coarse cell horizontally and vertically, so an interior B cell covers parts of four A cells. This second footprint lets the location of a large river within a cell influence the search across its boundaries. Both scale factors must be positive even integers so each half-cell shift falls on a fine-pixel boundary. Only complete A cells appear in the output, so leftover rows or columns at the bottom or right have no output cell. [DMM in fdup](../fdup/upscalers/dmm.py)

1. In a source A cell, locate the fine pixel with the highest valid accumulation. Find the B cell that contains this first maximum.
2. Locate the highest valid accumulation in that B cell. The A cell containing this second maximum is the proposed receiver. For tied fine maxima, DMM favours the pixel nearest the centre of the footprint being searched, then the uppermost and leftmost among remaining ties.
3. If the second maximum falls back in the source A cell, examine its eight valid A-grid neighbours. Choose the neighbour with the largest maximum that strictly exceeds the source maximum. If none qualifies, the cell is terminal. If the second maximum identified a different A cell, the proposed link must be adjacent and its cell maximum must exceed the source maximum. A failed check gives a terminal cell. A source footprint with no valid accumulation is NoData.

Imagine a river near the east side of its A cell. Its maximum lies in a B footprint that straddles the eastern boundary. If the river gains area on the far side, that larger value can identify the eastern neighbour directly. A large river lying elsewhere in the eight-neighbourhood will be outside this particular search footprint. In the fallback search all eight neighbours are eligible, and DMM ranks them by maximum accumulation without the distance adjustment used by NSA.

After the initial assignment, fdup checks local routing conflicts. For a pair of cells pointing directly at one another, the correction makes the cell with the larger maximum terminal. Where diagonal links cross, it can replace a diagonal by an edge-aligned link. It also checks for remaining cycles of two to four cells confined to a two-by-two neighbourhood and breaks a detected cycle at the cell with the smallest maximum accumulation. These local edits can change a route selected by the two maxima. A DMM terminal should therefore be interpreted in the context of its neighbours before identifying it with a physical depression.

## Flow direction comparison along rivers

**If a river passes through a series of coarse cells on the fine map, do the coarse arrows connect those places?** The evaluator takes the two direction rasters and a set of fine river segments. Each segment has a headwater and a downstream endpoint, called its mouth. This can be the end of a tributary segment within a basin. The package's river-tree procedure identifies major paths first and follows the largest available inflowing branch upstream at a junction. [River segments](../fdup/utils/tree.py) · [Flow direction comparison](../fdup/evals/fdcomp.py)

For each segment, trace the fine arrows from headwater toward mouth and record the coarse cells visited in order. Count the number of consecutive fine river pixels in each visit. A meander can give one coarse cell several fine pixels of weight, or take the river back into a coarse cell visited earlier. Mapping uses the two rasters' geographic registration, including an offset in whole fine pixels. Use a common CRS, aligned pixel boundaries, integer scale factors on both axes, and segments within the comparison extent.

From every visit except the last, follow the **coarse** arrows until they first meet a cell on the reference path again. The route can take several steps through cells away from the path. A terminal cell, missing direction, grid exit, or a route that never reconnects gives no credit. The scoring options determine which reconnections count.

- **Default.** A first return to a different position on the segment earns credit, even if it is upstream. A jump over intermediate river cells can earn full credit for its starting position. Each intermediate position still has its own test.
- **Strict downstream ordering** (`strict_downstream`). The first return must be to a position farther along the fine path toward the mouth. A first return solely upstream fails at that point.
- **Cascading correctness** (`cascade`). Downstream ordering also applies. A return earns credit only if the downstream position it reaches also has a successful connection onward, through to the final position. A downstream break can therefore remove credit far upstream.
- **Detour penalty** (`alpha`). For an accepted return through *s* off-path coarse cells, the starting position receives weight `1 / (1 + alpha × s)`. The default of zero gives an accepted detour full weight. A positive value discounts a longer detour more heavily. This counts cells off the path, without measuring their physical distance from the channel.

The segment score is the sum of credited fine-pixel weights divided by the total number of fine river pixels in the scored visits. The final visit, which serves as the destination, contributes to neither sum. Suppose three successive coarse cells contain four, two, and three fine river pixels. The first route returns to the second after one off-path cell, and the second goes directly to the third. The default score is 1. With `alpha = 1`, the first visit gets half credit and the score is (4 × ½ + 2) / 6, or about **0.67**. The three pixels in the destination cell never enter the denominator.

To see why the ordering rule matters, suppose a fine segment visits A, B, C, then D, with equal fine-pixel counts in the three scored cells. On the coarse map A and B point at each other while C points to D. With the default settings, all three starts reach another position on the reference path and the score is **1**. Strict ordering rejects B's upstream return to A, giving **⅔**. Cascading also removes A's credit because its connection through B fails. Only C connects through to D, giving **⅓**.

The output contains one value per segment. An evaluable score ranges from 0 to 1, with larger values indicating more of the reference path met the selected criterion. A score of **−1** means the entire traced segment lay in a single coarse cell. Exclude it from an accuracy average and report how many such segments there were. A high proportion identifies a resolution at which many fine tributaries have no intercell route to evaluate.

## Watershed overlap and the Ochiai measures

**How much of the same land drains to the selected outlet in each network?** Delineate the fine and coarse watersheds separately by following upstream connections from geographically corresponding pour cells. For comparison, expand each coarse watershed cell to its block of fine pixels, carrying its inside/outside value to every pixel in the block. Crop or pad to the fine reference grid. The two masks must then have identical CRS, pixel geometry, dimensions, and origin. Expansion preserves the block-shaped coarse boundary. [Watershed comparison](../fdup/evals/wscomp.py) · [Grid matching](../fdup/utils/match_grids.py)

Let *F* be the fine watershed area, *C* the coarse watershed area on the comparison grid, and *I* the area marked inside both. The usual Ochiai coefficient is **I / √(F × C)**. fdup returns its **square**, **I² / (F × C)**, together with a mask of the intersection. The two factors have a geographic meaning. *I/F* is the share of the fine basin recovered. *I/C* is the share of the coarse basin that falls inside the fine one. Swapping the masks leaves the score unchanged. On projected rasters fdup gives each pixel the same map area. On geographic rasters it weights by area at the pixel row's latitude.

For example, if the fine basin is 100 km², the coarse basin is 80 km², and they share 60 km², the coarse basin recovers 60% of the reference. Of the land it assigns to the outlet, 75% lies inside the reference. The reported score is **0.60 × 0.75 = 0.45**. The ordinary coefficient would be about 0.671. In this case, 40 km² of the reference basin were missed and the coarse network assigned 20 km² of additional land to the outlet.

Identical nonempty masks score 1. Disjoint masks score 0, and fdup assigns 0 when either mask is empty. Complete containment by itself gives the smaller area divided by the larger area. A 50 km² basin wholly inside a 100 km² basin therefore scores 0.5. The intersection mask locates the common land. Comparing that mask with each original basin locates the missing tributary or the extra land across a divide. Even perfect overlap leaves open how water travels **inside** that common boundary.

## HWC and nested watershed conformity

**Hierarchical watershed comparison (HWC)** measures watershed overlap throughout the coarse basin upstream of a selected coarse pour cell. It uses aligned fine flow direction, fine flow accumulation, and coarse flow direction grids. For each eligible coarse cell, HWC measures the coarse watershed on the fine grid so that partial coarse cells at the raster edge contribute only the area covered by fine pixels. Set `upstream_area_threshold` to restrict the comparison to coarse watersheds of at least that area. Areas are in km² for geographic grids and squared CRS units for projected grids. [HWC evaluator](../fdup/evals/hwc.py)

The first **potential representative pixel** (PRP) is the valid fine pixel with the highest accumulation inside the coarse cell. The remaining candidates are all other valid perimeter pixels whose D8 direction leaves the coarse cell. They rank by descending accumulation, with row-major order breaking accumulation ties. HWC compares each candidate's fine watershed to the coarse watershed using the squared Ochiai score. The candidate with the highest score becomes the **final representative pixel** (FRP). The earlier candidate wins a score tie, so HWC can stop scoring once it reaches 1.

HWC returns a per-cell table and a coarse-aligned float32 similarity grid. The grid contains the selected FRP's squared Ochiai score and NaN for unevaluated cells. The table columns, in order, are `cell_row`, `cell_col`, `max_pixel_row`, `max_pixel_col`, `frp_row`, `frp_col`, `frp_rank`, `coarse_upstream_area`, `fine_max_upstream_area`, `frp_upstream_area`, `similarity`, `err_frp`, and `err_max`. The maximum pixel coordinates and `fine_max_upstream_area` refer to the first PRP and its watershed. The two signed relative errors use different fine watershed areas as the reference.

- `err_frp` is **(coarse area − FRP watershed area) / FRP watershed area**.
- `err_max` is **(coarse area − watershed area of the first PRP) / watershed area of the first PRP**.

A coarse area of 90 km² against a fine area of 120 km² gives −0.25, a 25% underestimate. An error of +0.25 means a 25% overestimate. Use the same physical area units at both resolutions to account for the difference in cell size. A coarse cell with multiple channels can have a high-accumulation candidate on one channel and a better watershed match on another. Comparing the two table errors shows how the fine outlet choice changes the area comparison. Coarse cells outside the selected basin, below the area threshold, or without a valid candidate have NaN similarity values and are omitted from the table.

A downstream run of negative errors beginning below a junction is consistent with the coarse network losing a tributary. Follow its route to test that explanation. HWC samples the basin connected in the coarse network, so a fine tributary diverted to another basin can disappear from the sample. At a large outlet, gains from one tributary can offset losses from another, so a near-zero outlet error can coexist with substantial errors upstream. Near a confluence, the selected side of the junction determines whether one tributary or both enter the comparison. A gauge coordinate can be snapped to the highest-accumulation coarse cell within a search radius. [Pour-point snapping](../fdup/utils/pour.py)

The HWC scatterplot places coarse upstream area on a log10 x-axis and similarity on a linear y-axis from 0 to 1. Its colormap encodes `err_max`, centered at zero. Optional statistics display the **hierarchical similarity score (HSS)**, the coarse-area-weighted mean similarity over plotted cells.

**HSS = Σᵢ (coarse upstream areaᵢ × similarityᵢ) / Σᵢ coarse upstream areaᵢ**.

## Flow direction windroses

A **windrose** groups the arrows on a flow-direction raster by their downstream compass direction. Its eight bins run clockwise from east (E, SE, S, SW, W, NW, N, NE). A southerly bin here means water flows **toward** the south. The evaluator considers the supplied raster as a whole, omitting sinks and NoData. To describe a watershed or a channel network alone, first mask the direction raster to that footprint. Without a stream mask, valid hillslope arrows contribute alongside channel arrows. [Windrose calculation](../fdup/evals/windrose.py)

In **count mode** each routed cell adds one to its direction. In the default **distance mode**, each contributes the centre-to-centre length of one step in its assigned direction. Square projected pixels give a diagonal link √2 times the weight of an edge link. Geographic grids use great-circle distances that vary by row, reflecting the shorter east–west spacing at higher latitudes. Projected distances are computed directly from the map spacing, so absolute lengths are in metres for a metre-based projection. The calculation uses the source cell's direction and nominal step length, including at the edge of a mask. It does not check membership of the receiving cell.

The output gives both the eight raw totals and their shares of the overall total. For 100 m square pixels, ten east links and ten southeast links give 50% in each bin by count. By length they contribute 1,000 m and approximately 1,414 m, or about **41% east and 59% southeast**. Both descriptions are correct, so compare like weighting with like weighting. A grid containing only sinks or NoData produces zero totals and eight zero shares.

A stronger eastward lobe after upscaling means a larger share of the counted arrows or routed length points east in the selected footprint. Moving the same arrows from one tributary to another leaves the distribution unchanged. Sink creation can also remove arrows from the denominator. The raw total and the area of coverage help interpret a change in the normalized percentages.

## Earth Mover’s Distance between windroses

**Earth Mover’s Distance (EMD)** summarizes how far directional shares would have to move around the compass to transform one windrose into the other. The inputs are two nonnegative, eight-bin distributions in the same compass order, each summing to one (within 0.000001). Use the normalized shares. An all-zero windrose has no directional distribution for this comparison. [Circular EMD in fdup](../fdup/evals/windrose.py)

Imagine redistributing a unit total of mass among the eight compass bins. Moving a fraction to an adjacent bin costs that fraction times one step. The compass is circular, so east and northeast are one step apart across the end of the bin list. EMD uses the least total transport cost around this circle. It divides that cost by four, the greatest possible shortest distance between two bins, to give a score from 0 to 1. These steps measure separation among **direction categories**. They have no length in metres on the landscape.

Identical distributions yield **0**. Moving an entire eastward distribution to northeast costs one step and gives **0.25**. Moving it to west costs four steps and gives **1**. If only 20% changes from east to northeast and the other 80% stays east, the distance is **0.05**. Small shifts in neighbouring directions therefore contribute less than reversals of the same share. The value alone gives neither the direction of change nor its location. The two windroses show which bins changed, and the route and basin comparisons show where a change may matter.

## Reading the results together

Consider a coarse arrow just upstream of a confluence that sends a tributary across a drainage divide. Much of the original tributary can still route correctly until that last link. Default segment scores can remain high over its upstream reaches. For a segment spanning the break, the cascading rule can remove credit from positions far upstream because their routes no longer connect through to the segment mouth. On the receiving side of the intended confluence, HWC can show an area deficit. The fine-only portion of the watershed mask can reveal the missing tributary's extent. Yet changing one arrow among thousands may barely move the regional windrose or its EMD.

The converse can happen inside a single basin. Straightening a meander can change the balance of diagonal and cardinal links while leaving the outlet's contributing area and watershed outline almost unchanged. For a gauge-area application, the HWC area error at the gauge and the basin overlap directly address how much land contributes and where it lies. For routing along a particular reach, the segment score, its reconnection settings, and the mapped route address continuity. For a regional question about directional bias, the two windroses and their EMD summarize the change at the relevant scale. In each case the fine raster is the reference drainage model. Agreement with it measures preservation through upscaling.

### Original descriptions of the upscaling methods

- COTAT was introduced for deriving coarse flow directions for gridded hydrologic modelling. [Reed (2003)](https://doi.org/10.1029/2003WR001989)
- COTAT+ refines the choice of cell outlet using evidence from the flow path inside the cell. [Paz et al. (2006)](https://doi.org/10.1029/2005WR004544)
- The original network scaling work describes using drainage-area information to derive coarser river networks. [Fekete et al. (2001)](https://doi.org/10.1029/2001WR900024)
- The original Double Maximum Method describes upscaling river networks using two offset grids. [Olivera et al. (2002)](https://doi.org/10.1029/2001WR000726)
