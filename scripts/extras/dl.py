import os,sys,time; sys.path.insert(0,'scripts'); from mcp import call
T="rustic_stone_wall castle_brick_07 wood_table_worn dark_wooden_planks stone_tiles_02 painted_plaster_wall pine_bark bark_brown_01 quatrefoil_jacquard_fabric poly_wool_herringbone".split()
M="ArmChair_01 round_wooden_table_01 vintage_oil_lamp brass_candleholders mantel_clock_01 wicker_basket_01 book_encyclopedia_set_01 decorative_book_set_01 fancy_picture_frame_01 fancy_picture_frame_02 tea_set_01 fir_sapling_medium Ottoman_01 brass_vase_03 Lantern_01 dry_branches_medium_01 horse_statue_01 wooden_bookshelf_worn".split()
t=time.time()
for k,L in(('textures',T),('models',M)):
    for n in L:
        try:
            r=call('download_polyhaven_asset',{'asset_id':n,'asset_type':k,'resolution':'2k'})
            x=r.get('result',r); print(f"{time.time()-t:.0f}s",n,str({a:b for a,b in x.items() if a in('success','error','material','imported_objects','message')})[:260],flush=True)
        except Exception as e: print(n,'EXC',e,flush=True)
OUT=os.path.abspath('work/assets.blend')
print(call('execute_code',{'code':f"import bpy\nbpy.ops.file.pack_all()\nbpy.ops.wm.save_as_mainfile(filepath={OUT!r})\nprint('saved')"}))
