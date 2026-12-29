# usage: scale.sh out  (reads "who name d lam delta p" lines on stdin, 4 jobs at a time, one thread each, 60 s limit)
Y="${PYTHON:-python}"
while read -r l; do echo "$l"; done | xargs -P 4 -I{} bash -c 'r=$(timeout 60 '"$Y"' -W ignore exp_praxis.py {} 2>/dev/null | grep "^{"); if [ -n "$r" ]; then echo "$r"; else echo "FAIL {}"; fi' > "$1"
