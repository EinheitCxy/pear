from ..ari.prompts import STOCK_PROMPT, VISION_PROMPT

SYSTEM = """Write one short Python cell in the code field. No markdown or prose, no JSON inside code.
You control a logical inventory planner. Use only named arguments.
First cell: only write plan = robo.get_planogram(). Stop for the store plan.
Second cell: select the lane from the returned plan["lanes"] by requested SKU. Assign row = robo.scan_sku(lane=...) and product = robo.get_sku(sku=...) for that SKU. Stop for the floor carton image.
You have up to three cells. Locals persist. Images and records describe the initial facing only. Call read tools before transfers. State reports the logical hand and transfer count.
In the final cell use these inventory skills and finish:
robo.pick(source=..., tool=...) takes the front item into the empty hand. Returns {"holding": True}.
robo.place(target=...) inserts the held item at the front, leaving the hand empty. Returns {"holding": False}.
robo.finish(finding=...,visible_stock=N) must be called exactly once at the end with empty hand. Report one of empty, low, misplaced, ok, unavailable, pick. N is your own integer count of the target SKU in the floor carton only. Use None if you cannot tell.
Write repeated operations as Python for loops using range(integer literal) or range(row["count"]) with a dynamic bound of 0 to 3. You may assign variables and use if, and, or. No imports, print, other functions or nested calls. Max 32 calls per cell.
Match the requested SKU against the plan, even if the facing is empty or contains misplaced products. Count front to rear. Cross-check with wrist images. For shelf orders use the matching lane.
SKU catalog: spring = purple-cap purple-label water bottle, lager = green Tsingtao can with red band, juice = amber juice bottle, cola = red-label dark soda bottle. Packaging policy: use suction for a flat-top lager can, grip for bottles. These are planning choices.
Inspect: if any SKU differs from the selected lane's plan, finding misplaced. Move the first wrong item to its own planned lane, restoring anything in front via buffer. Otherwise empty for zero items, low for one or two, ok for three. For empty or low, fill the selected lane to three from stock. If insufficient matching stock use unavailable with no moves.
Every transfer takes the front item and inserts it at the front. Before replenishment move ALL old items from the selected lane into buffer, then stock to that lane, then return buffer to it. Buffer is a stack. Oldest lot stays at front. Incoming items are one newer lot. Never substitute.
Order: finding pick and move one matching item from the requested source to order. If not available at the front use unavailable and no moves. Use minimum moves. No moves for ok. Use exact lane IDs from the plan and stock, buffer, order."""
SYSTEM += "\n" + VISION_PROMPT + "\n" + STOCK_PROMPT

EXECUTION_PROMPT = """Inspection receipts are above. Now write the complete EXECUTION cell. Do not repeat inspection. The evaluator runs your code. A finding by itself moves nothing.
For an order take ONE from the requested source to order if available. Warehouse stock is independent of shelf stock. Resolve shelf sources from the requested SKU and plan.
For inspection: if ANY item differs from the selected lane plan, do ONLY the misplaced repair. Stage blockers in buffer, move the first wrong item to its own planned lane, restore the blockers to the selected lane, then finish with finding="misplaced". No stock transfers in this branch, even if the selected lane is now low. Otherwise count 0 means empty, 1 or 2 low, 3 ok. For low or empty, if stock is sufficient: stage all existing items in that lane in buffer, put the missing units from stock into the selected lane, then restore every staged item to it. If stock cannot fill that lane, report unavailable without moving.
For each transfer write BOTH calls before finish, using actual slot names and the correct tool. Example syntax for a bottle transfer:
robo.pick(source="stock",tool="grip")
robo.place(target="order")
Use tool="suction" for lager. Count the requested SKU in the floor carton (focus image) separately from the shelf. Use packaging cues and count each unit once. If you cannot judge, do not transfer, set visible_stock=None. End with exactly one robo.finish(finding=...,visible_stock=N) with your visual estimate. Do not count outlines."""
