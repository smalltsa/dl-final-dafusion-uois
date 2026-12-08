#!/bin/bash
cd /root/uois/data/tod_zip
curl -sL -C - --retry 20 --retry-delay 30 -o TOD.rar "https://utdallas.app.box.com/index.php?rm=box_download_shared_file&shared_name=7y8pqm9woo0gwi2r3quba23phj9zxtlk&file_id=f_1147606200880"; echo "TOD_DL rc=$? size=$(stat -c %s TOD.rar) expect 37037820344"
