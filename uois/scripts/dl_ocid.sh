#!/bin/bash
cd /root/uois/data
curl -sL -C - --retry 5 -o OCID-dataset.tar.gz "https://researchdata.tuwien.at/api/records/pcbjd-4wa12/files/OCID-dataset.tar.gz/content"; echo "OCID_DL $? $(stat -c %s OCID-dataset.tar.gz)"
md5=$(md5sum OCID-dataset.tar.gz | cut -d" " -f1); echo "OCID_MD5 $md5 expect aa0eff01f75104c40e4243e6f892a757"
[ "$md5" = aa0eff01f75104c40e4243e6f892a757 ] && mkdir -p /opt/uoisl && tar xzf OCID-dataset.tar.gz -C /opt/uoisl && echo OCID_UNTAR $? && ln -sfn pd /opt/uoisl/OCID-dataset/ARID10/floor/bottom/fruits/seq37/pcd
echo OCID_DONE
