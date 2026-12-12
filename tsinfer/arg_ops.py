#
# Copyright (C) 2018-2026 University of Oxford
#
# This file is part of tsinfer.
#
# tsinfer is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# tsinfer is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with tsinfer.  If not, see <http://www.gnu.org/licenses/>.
#
"""
Operations on ARG (Ancestral Recombination Graph) topology.
"""

from . import arg_builder

PC_ANCESTOR_INCREMENT = arg_builder.PC_ANCESTOR_INCREMENT
NODE_IS_PC_ANCESTOR = arg_builder.NODE_IS_PC_ANCESTOR
is_pc_ancestor = arg_builder.is_pc_ancestor


def compress_paths(ts):
    """Compress a standalone panel. The matching loop uses its existing builder."""
    builder = arg_builder.ArgBuilder(ts.dump_tables())
    builder.compress_paths()
    return builder.tree_sequence()
