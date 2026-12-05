```bash
[ ! -f ~/.bash_cdd ] && touch ~/.bash_cdd
source ~/.bash_cdd

# scd [cdd] path/to/cdd
# scd remove cdd
# scd ls

function scd() {
    local alias_name="$1"
    local dir_path="$2"

    # Check if the action is to list aliases
    if [ -z "$alias_name" ] || [ "$alias_name" = "help" ] || [ "$alias_name" = "-h" ]; then
        # scd ls
        echo
        echo "[Help function] for setting cdd aliases"
        echo " - 'scd [-h]/[help]' for this help message"
        echo " - 'scd ls' to list aliases"
        echo " - 'scd cd? ?/relative/path/? to set alias'"
        echo " - 'scd [rm/remove] (cdd) to remove alias'"
        echo
        return
    fi
    if [ "$alias_name" = "ls" ] || [ "$alias_name" = "list" ]; then
        echo "Current aliases in ~/.bash_cdd:"
        echo
        cat ~/.bash_cdd
        echo
        return
    fi

    # Check if the action is to remove an alias
    if [ "$alias_name" = "rm" ] || [ "$alias_name" = "remove" ]; then
        # Check if an alias name is provided
        if [ -z "$dir_path" ]; then
                echo "Usage: scd remove alias_name"
                return
        fi

        if [[ ! "$dir_path" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]; then
            printf 'Invalid alias name: %s\n' "$dir_path" >&2
            return 1
        fi
        local alias_line
        alias_line=$(grep "^alias $dir_path=" ~/.bash_cdd)

        if [ -n "$alias_line" ]; then
                # Remove the alias line from ~/.bash_cdd
                sed -i "/^alias $dir_path=/d" ~/.bash_cdd

                echo "Removed $alias_line"
        else
                echo "Alias not found: $dir_path"
        fi

        return
    fi

    # If only one argument is provided, treat it as the path and use the default alias 'cdd'
    if [ -z "$dir_path" ]; then
        dir_path="$alias_name"
        alias_name="cdd"
    fi

    # Get the absolute path
    if [[ ! "$alias_name" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]; then
        printf 'Invalid alias name: %s\n' "$alias_name" >&2
        return 1
    fi
    local abs_path quoted_path alias_line
    abs_path=$(realpath -- "$dir_path") || return
    [[ -d "$abs_path" ]] || return 1
    printf -v quoted_path '%q' "$abs_path"
    printf -v alias_line 'alias %s=%q' "$alias_name" "cd $quoted_path"

    # Check if the alias already exists in the file
    if grep -q "^alias $alias_name=" ~/.bash_cdd; then
        sed -i "/^alias $alias_name=/d" "$HOME/.bash_cdd" || return
    fi
    printf '%s\n' "$alias_line" >> "$HOME/.bash_cdd" || return

    # Source the updated file to apply the changes immediately in the current shell session
    source ~/.bash_cdd

    echo "$alias_name set to 'cd $abs_path'"
}


# some more ls aliases
alias ll='ls -alF'
alias la='ls -A'
alias l='ls -CF'

alias tt='screen'
# tmux
alias tm="tmux new -A -s"
alias tmls="tmux ls"

alias dff='df -h ./'
alias duu='du -ah --max-depth=1 ./ | sort -hr'
alias sorc='source ~/.bashrc'
alias souv='source .venv/bin/activate'

alias python='python3'

function pssu() {
    # List SSH daemon processes owned by the current user.
    local pids
    pids=$(ps -u "$(id -un)" -o pid=,comm= | awk '$2 ~ /(^|\/)sshd$/ {print $1}')

    if [ -z "$pids" ]; then
        echo "No sshd processes found."
        return
    fi

    echo "Found sshd PIDs:"
    echo "$pids"

    # keep the last one, kill others
    local keep_pid old_pids
    keep_pid=$(echo "$pids" | tail -n1)
    old_pids=$(echo "$pids" | head -n -1)

    if [ -z "$old_pids" ]; then
        echo "Only one sshd PID ($keep_pid). Nothing to kill."
        return
    fi

    echo "Will KEEP: $keep_pid"
    echo "Will KILL: $old_pids"

    # confirm
    read -r -p "Stop the older SSH sessions? [y/N] " ans
    echo
    if [[ "$ans" != y && "$ans" != Y ]]; then
        echo "Aborted."
        return
    fi

    kill $old_pids && echo "Killed: $old_pids"
}

alias gpuu='watch -n 0.1 nvidia-smi'

function supertranspose() {
    awk '{
            for (i=1; i<=NF; i++)  {
                    a[NR,i] = $i
            }
        }
        NF>p { p = NF }
        END {
            rowname["1"] = "the GPU id:\t";
            rowname["2"] = "used memory:\t";
            for(j=1; j<=p; j++) {
                if (a[1,2] <= 200)
                    str=rowname[j]"\033[1;35m"a[1,j]"\033[37m"
                else
                    str=rowname[j]a[1,j]
                for(i=2; i<=NR; i++){
                    if (a[i,2] <= 200)
                        str=str"\t\033[1;35m"a[i,j]"\033[37m";
                    else
                        str=str"\t"a[i,j];
                }
                print str
            }
        }' $1
}

function gg(){
    nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,nounits,noheader | awk '{print substr($1, 1, 1) " " $3-$2}' | sort -n -k1.3 | supertranspose
}


LS_COLORS=$LS_COLORS:'di=36:*.py=0;37:' ; export LS_COLORS



function file_count(){
        ls -1A | wc -l
}

function cd {
        DIR="$*";
                # if no DIR given, go home
                if [ $# -lt 1 ]; then
                                DIR=$HOME;
        fi;
        builtin cd "${DIR}" &&\
        export PS1="\[\033[31m\]\u\[\033[90m\] at \[\033[32m\]\h \[\033[90m\]in \[\033[33m\]\w \$(parse_git_branch)\[\033[0m\] $ "
        if [ $(file_count) -gt 30 ]; then
                ls -b | head -30 | xargs ls -F --color=auto
                echo -e "\e[90m......total $(file_count) files/directories \e[0m"
        else
                ls -F --color=auto
        fi
        }

PROMPT_DIRTRIM=2

function hello(){
        echo -e "\e[90m+ + + + + + + + + + + + + + + + + + + + + + + + cuda"
        echo ""
        echo -e "\e[1;31m  This is\e[38;5;208m the day\e[33m that THE LORD\e[32m has made"
        echo -e "\e[38;5;64m    And we'll\e[96m rejoice and\e[34m be glad\e[35m in it!!\e[0m\e[90m"
        echo ""
        echo "+ + + + + + + + + + + + + + + + + + + + + + + + 12.0"
        echo -e "\e[38;5;208m  opening the directory configured by cdd \e[0m"
        echo -e "\e[38;5;208m  starting location for current projects \e[0m"
        cdd
}


if [[ -n "$CUDA_HOME" && -d "$CUDA_HOME/bin" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
fi


# ################ GIT FUNCTIONS ################################################
# function parse_git_branch() {
#     git branch 2>/dev/null | sed -n -e 's/^\* \(.*\)/ [\1]/p'
# }

# --- helpers ---------------------------------------------------------------
# ---------- tiny helpers: zero-git, zero-block --------------------------------
_git_find_gitdir() {  # find .git dir without calling `git`
    local d="$PWD"
    while [[ "$d" != "/" ]]; do
        if [[ -d "$d/.git" ]]; then
            printf '%s/.git\n' "$d"; return 0
        elif [[ -f "$d/.git" ]]; then
            # submodules/worktrees: .git is a file: "gitdir: <path>"
            local p; p=$(sed -n 's/^gitdir: //p' "$d/.git")
            [[ -n "$p" ]] && printf '%s\n' "$(builtin cd "$d" && builtin cd "$p" 2>/dev/null && pwd -P)" && return 0
        fi
        d=${d%/*}
        [[ -z "$d" ]] && d="/"
    done
    return 1
}

_git_head_branch_fast() {  # read branch or short sha from HEAD (no `git`)
    local gitdir="$1" head; [[ -r "$gitdir/HEAD" ]] || return 1
    read -r head < "$gitdir/HEAD"
    if [[ "$head" == ref:\ * ]]; then
        printf '%s\n' "${head##*/}"
    else
        printf '%.7s\n' "$head"
    fi
}

# ---------- async updater: fetch + recompute ahead/behind -> cache ------------
_git_prompt_refresh_async() {
    local gitdir; gitdir=$(_git_find_gitdir) || return
    local worktree="${gitdir%/.git}"
    local lock="$gitdir/.prompt_fetch.lock"
    [[ -d "$lock" ]] && return
    mkdir "$lock" 2>/dev/null || return

    # fully detach so prompt never waits; also protects against pile-ups
    nohup bash -c '
        git -C "$0" fetch --quiet --no-tags --prune >/dev/null 2>&1

        # compute status (okay to use git here; we are async)
        branch=$(git -C "$0" symbolic-ref --short -q HEAD 2>/dev/null || git -C "$0" rev-parse --short HEAD)
        upstream=$(git -C "$0" rev-parse --abbrev-ref --symbolic-full-name @{upstream} 2>/dev/null || true)
        ahead=0; behind=0
        if [[ -n "$upstream" ]]; then
            ahead=$(git -C "$0" rev-list --count "${upstream}..HEAD" 2>/dev/null || echo 0)
            behind=$(git -C "$0" rev-list --count "HEAD..${upstream}" 2>/dev/null || echo 0)
        fi

        dirty=0
        git -C "$0" status --porcelain --ignore-submodules=dirty | grep -q . && dirty=1

        color="GRY"; [[ $behind -gt 0 ]] && color="RED"
        if [[ $behind -eq 0 && ( $dirty -gt 0 || $ahead -gt 0 ) ]]; then color="ORG"; fi

        printf "%s|%s\n" "$branch" "$color" > "$1/.prompt_cache"
        rmdir "$1/.prompt_fetch.lock" 2>/dev/null || true
    ' "$worktree" "$gitdir" >/dev/null 2>&1 & disown
}

# ---------- instant prompt: read cache + print, then kick async ---------------
# RED = behind (pull); ORG = dirty or ahead (commit/push); GRY = clean
parse_git_branch() {
    local gitdir; gitdir=$(_git_find_gitdir) || return

    # 1) print immediately from cache/HEAD (no git calls)
    local branch token
    if [[ -r "$gitdir/.prompt_cache" ]]; then
        IFS='|' read -r branch token < "$gitdir/.prompt_cache"
    fi
    [[ -z "$branch" ]] && branch=$(_git_head_branch_fast "$gitdir") || true
    [[ -z "$token"  ]] && token="GRY"

    # readline-safe colors
    local C_RED=$'\001\033[31m\002' C_ORG=$'\001\033[38;5;208m\002' C_GRY=$'\001\033[90m\002' C_RST=$'\001\033[0m\002'
    local C="$C_GRY"; [[ "$token" == "RED" ]] && C="$C_RED"; [[ "$token" == "ORG" ]] && C="$C_ORG"
    printf "%s[%s]%s" "$C" "$branch" "$C_RST"

    # 2) fire-and-forget refresh AFTER printing (never blocks PS1)
    _git_prompt_refresh_async
}

# --- sync cache refresh (no fetch; pull already updated refs) ---------------
_git_prompt_refresh_now() {
    local gitdir; gitdir=$(_git_find_gitdir) || return
    local wt="${gitdir%/.git}"

    local branch upstream ahead=0 behind=0 dirty=0
    branch=$(git -C "$wt" symbolic-ref --short -q HEAD 2>/dev/null || git -C "$wt" rev-parse --short HEAD)
    upstream=$(git -C "$wt" rev-parse --abbrev-ref --symbolic-full-name @{upstream} 2>/dev/null || true)

    # recompute status
    if [[ -n "$upstream" ]]; then
        ahead=$(git -C "$wt" rev-list --count "${upstream}..HEAD" 2>/dev/null || echo 0)
        behind=$(git -C "$wt" rev-list --count "HEAD..${upstream}" 2>/dev/null || echo 0)
    fi
    git -C "$wt" status --porcelain -uno --ignore-submodules=dirty | grep -q . && dirty=1

    local color="GRY"
    (( behind > 0 )) && color="RED"
    if (( behind == 0 && (dirty > 0 || ahead > 0) )); then color="ORG"; fi

    printf "%s|%s\n" "$branch" "$color" > "$gitdir/.prompt_cache"
}

# --- wrap `git pull`, `git push` to refresh cache synchronously -------------------------
git() {
    case "$1" in
        pull)
            command git "$@" || return
            _git_prompt_refresh_now 2>/dev/null
            return
            ;;
        push)
            command git "$@" || return
            _git_prompt_refresh_now 2>/dev/null
            return
            ;;
    esac
    command git "$@"
}

function dogit() {
    git add .
    if [ $# -eq 0 ]
        then
            echo "No arguments supplied"
            git commit -m "just another commitment to greatness"
        else
            git commit -m "$*"
    fi
    git push
    _git_prompt_refresh_now 2>/dev/null
}

function domerge(){
    echo "a function for merging to main branch"
}


# ################ GIT FUNCTIONS #################################
```
