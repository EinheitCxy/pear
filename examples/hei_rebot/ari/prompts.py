OBSERVE_PROMPT = """robo.state() reads current state. robo.image(camera="front", pixel_xy=[x,y]) reads RGB at an optional pixel.
robo.show(camera="front",box_xyxy=[x0,y0,x1,y1]) requests a snapshot crop as the next turn's fourth image. Box optional, end exclusive. One crop per turn. Cameras: front, left_wrist, right_wrist."""
VISION_PROMPT = (
    OBSERVE_PROMPT + '\nrobo.segment(query=...,camera="front") returns visible marker polygons and boxes in pixels.'
)
STOCK_PROMPT = """robo.get_planogram() reads store rules for lanes, capacity and threshold. robo.get_sku(sku=...,prompt=...) looks up the package description and asks SAM 3.1 for a visual hint. Extra prompt optional. The next focus photo shows the whole carton. One cyan outline is only a candidate, even when no match exists. Count matching units yourself. robo.get_inventory() requests the raw carton photo. Only one of get_sku, get_inventory or show per cell. Missing photo returns unknown.
Choose the lane whose planned product matches the requested SKU. robo.scan_sku(lane=...) reads its shelf-edge tag from RGB and returns status, count and items (SKU strings front to back) from RGB. If unknown, inspect the images yourself.
robo.locate(query="spring",index=0) returns nominal cap xyz in metres across tagged facings, front camera only. Index is zero-based depth, omit for a unique match. Segment queries spring, lager, juice, cola refer to caps or can tops."""
