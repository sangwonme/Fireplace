import sys; sys.path.insert(0,'scripts'); from mcp import call
for n in "rock_boulder_dry rock_face_03 snow_02".split():
    r=call('download_polyhaven_asset',{'asset_id':n,'asset_type':'textures','resolution':'2k'}); print(str(r)[:150])
