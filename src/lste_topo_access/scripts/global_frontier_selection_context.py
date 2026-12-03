"""Per-cycle state and topology policy for frontier selection.

This module contains the state that must be rebuilt for every selection pass:
diagnostic counters, the current structural-place view, and the directional
sealed-portal rule.  It deliberately contains no candidate scoring or ROS
planner calls, so those policies can evolve independently.
"""

import math

import numpy as np

from global_frontier_models import FrontierSelectionContext
from global_frontier_topology import grid_reachable_without_closed_places
from global_frontier_work_item_components import observation_supports
from global_frontier_place_partition import (partition_place, branch_opening_width,
    leaking_portal_sides, clip_place_mask_to_portal_side)


class GlobalFrontierSelectionContextMixin:
    """Build and audit the topology context used by one selection pass."""

    def _reset_frontier_selection_metrics(self):
        """Clear diagnostics published with the next route-selection event."""
        self.last_visibility_coverage_skips = 0
        self.last_covered_place_transit_skips = 0
        self.last_covered_place_footprint_cells = 0
        self.last_covered_place_footprint_anchors = 0
        self.last_place_graph_hop_skips = 0
        self.last_place_graph_unresolved_candidates = 0
        self.last_observed_place_reentry_skips = 0
        self.last_ready_to_exit_reentry_skips = 0
        self.last_ready_place_coverage_skips = 0
        self.last_selected_place_hops = None
        self.last_observation_departure_footprint_cells = 0
        self.last_observation_departure_anchor_count = 0
        self.target_region_claim_cross_region_skips = 0
        self.last_semantic_pursuit_forward_candidates = 0
        self.last_target_direction_candidates = 0
        self.last_portal_sources = 0
        # A source is only a structural candidate. These separate audit
        # counters distinguish candidates seen from candidates that survived
        # every physical and graph-action admission gate.
        self.last_portal_candidates_seen = 0
        self.last_portal_hard_rejected = 0
        self.last_portal_executable_candidates = 0
        self.last_portal_endpoint_depth_rejections = 0
        self.last_portal_missing_transition_goals = 0
        self.last_portal_probe_candidates = 0
        self.last_portal_probe_viewpoint_rejections = 0
        self.last_structural_boundary_candidates = 0
        self.last_structural_boundary_rejections = 0
        self.last_structural_boundary_source_place_rejections = 0
        self.last_portal_probe_value_selection = None
        self.last_portal_decision = None
        self.last_portal_excluded = 0
        self.last_portal_rejected = 0
        self.last_portal_costmap_rejected = 0
        self.last_portal_heading_rejected = 0
        self.last_portal_costmap_fallbacks = 0
        self.last_wi_filter_dropped = {}
        self.last_portal_endpoint = None
        self.last_portal_covered_destination_skips = 0
        self.last_portal_source_side_rejections = 0
        self.last_portal_reverse_egress_count = 0
        self.last_portal_reverse_egress_region_id = None
        self.last_portal_covered_cycle_skips = 0
        self.last_portal_destination_class = None
        self.last_portal_unbound_reused = 0
        self.last_portal_unbound_reprojection_skips = 0
        # A portal certified and bound to a destination Place during GP
        # authentication otherwise falls between the unbound-probe path and
        # the transient-grid adjacent-transition path. These counters make its
        # re-exposure as a selectable doorway visible.
        self.last_portal_bound_reused = 0
        self.last_portal_bound_reprojection_skips = 0
        self.last_portal_bound_relaxed_reused = 0
        self.last_portal_gp_witness_admitted = 0
        self.last_sealed_portal_reentry_skips = 0
        self.last_sealed_portal_reentry_region_id = None
        self.last_sealed_portal_reentry_gate = None
        self.last_uncertified_place_transition_skips = 0
        self.last_graph_policy_rejections = 0
        self.last_graph_action_kind = None
        self.last_graph_action_reason = None
        # An observed source place may never dispatch a remote endpoint across
        # a doorway. These counters make the explicit portal conversion
        # visible in route-selection logs and benchmark evidence.
        self.last_cross_place_endpoint_deferrals = 0
        self.last_source_place_observed = False
        self.last_action_tier_order = ("unconstrained",)
        self.last_work_item_created = 0
        self.last_work_item_inherited = 0
        self.last_work_item_resolved_descendant_skips = 0
        self.last_work_item_failed_viewpoint_skips = 0
        self.last_work_item_alternative_viewpoints = 0
        self.last_selected_viewpoint_retry = False
        self.last_work_item_sensor_horizon_m = None
        self.last_work_item_place_scope_skips = 0
        self.last_crossed_portal_support_skips = 0
        # A selection pass evaluates several frontier endpoints along the
        # same BFS doorway. Cache its pure cut verdict for this one map epoch;
        # a later map snapshot deliberately starts from fresh evidence.
        self._portal_transition_certification_cache = {}

    def context_has_pending_local_work(self, context):
        """Return whether the current Place still owns local WorkItems.

        Source-side Portal probes stay in their own durable ledger.  They are
        outward evidence and may be selected before an unqualified doorway,
        but they do not make a completed local observation phase reopen.
        """
        if context is None or not getattr(self, "work_item_memory_enabled", True):
            return False
        if getattr(context, "target_observation_work_pending", False):
            return True
        target_work = getattr(self, "target_observation_work", None)
        if (
            target_work is not None
            and context.source_place_id is not None
            and target_work.has_pending(context.source_place_id)
        ):
            # Target observation is a mission WorkItem, not a detector
            # freshness window. Keep the current Place as the owner until the
            # task itself reports completion, even when ordinary frontier
            # descendants are temporarily absent from the latest SLAM map.
            return True
        ledger = getattr(self, "place_work_items", None)
        if ledger is None or context.source_place_id is None:
            work_pending = False
        else:
            portal_probe_ledger = getattr(self, "portal_probe_ledger", None)
            probe_for_work = (
                None if portal_probe_ledger is None
                else getattr(portal_probe_ledger, "probe_for_work_item", None)
            )
            work_pending = False
            for item_id, detail in (context.work_item_details or {}).items():
                if str(detail.get("state", "")) != "unresolved":
                    continue
                # Doorway WorkItems are settled by Portal evidence, not by
                # ordinary local coverage. Their Attempt may remain active
                # while the source/destination probe ledger advances.
                if callable(probe_for_work) and probe_for_work(item_id) is not None:
                    continue
                if ledger.work_item_is_available(item_id):
                    work_pending = True
                    break
        return work_pending

    def _update_place_partition(self, message, known_free, frontier, source_place_id,
                                seed_xy, epoch):
        """Cut Place-bound Portal gates in SLAM for WI ownership.

        A completed GP certification bounds source-side WI ownership even
        before crossing. Its far side stays unassigned until the physical
        crossing binds a destination Place; discovery alone supplies no cut.
        """
        if source_place_id is None or not callable(getattr(self, "transform_xy", None)):
            return None
        ledger = getattr(self, "portal_hypothesis_ledger", None)
        snapshot = getattr(ledger, "snapshot", None)
        records = snapshot() if callable(snapshot) else ()
        frame = message.header.frame_id or "map"
        # A SLAM map and its physical Portal witnesses must share a TF epoch.
        # A newer map->odom correction can move an otherwise valid entry seed
        # metres into unknown cells of the still-current raster.
        factory = getattr(self, "planar_xy_projector", None)
        if callable(factory):
            stamp = message.header.stamp
            tf_key = (frame, stamp.to_sec())
            projector = getattr(self, "_place_partition_projector", None)
            if tf_key != getattr(self, "_place_partition_tf_key", None) or projector is None:
                projector = factory(frame, "odom", stamp=stamp)
                self._place_partition_tf_key = tf_key
                self._place_partition_projector = projector
            # The raster keeps its original TF snapshot even after the TF
            # buffer evicts that time. A new raster never reuses this closure.
            project = (lambda *xy: None) if projector is None else projector
        else:
            project = lambda *xy: self.transform_xy(frame, "odom", *xy)
        # A Place is a persistent side of its entry gate, not whichever
        # component happens to contain the robot during a detour or return.
        dfs = getattr(self, "place_dfs", None)
        entry_portal_id = getattr(dfs, "nodes", {}).get(int(source_place_id), {}).get("portal_id")
        seed_source = "live_pose"
        if entry_portal_id is not None:
            entry = next((record for record in records
                          if record.get("id") == entry_portal_id
                          and record.get("destination_place_id") == int(source_place_id)), None)
            inside = None if entry is None else entry.get("physical_destination")
            seed_xy = None if inside is None else project(*inside)
            seed_source = "entry_portal_destination"
        portals = []
        for record in records:
            if (getattr(self, "gp_portal_assistance_enabled", False)
                    and record.get("gp_authentication_state") != "completed"):
                continue
            if bool(record.get("self_loop", False)):
                continue
            try:
                if (
                    record.get("source_place_id") is not None
                    and record.get("destination_place_id") is not None
                    and int(record.get("source_place_id")) == int(record.get("destination_place_id"))
                ):
                    continue
            except (TypeError, ValueError):
                pass
            if (int(source_place_id) not in (record.get("source_place_id"), record.get("destination_place_id"))
                    or record.get("state") not in ("certified", "selected", "crossed")):
                continue
            if (record.get("destination_place_id") is None
                    and record.get("gp_authentication_state") != "completed"):
                continue
            # A completed, measured certification already bounds source WI
            # ownership. Its far side remains unassigned until real crossing;
            # omitting this cut lets ordinary parent WI explore a child arm
            # before the graph has performed that crossing.
            gate, destination = record.get("physical_gate"), record.get("physical_destination")
            if gate is None or destination is None:
                continue
            projected_gate = project(*gate)
            projected_dest = project(*destination)
            # A Portal without measured opening width cannot supply a map cut.
            width = record.get("opening_width")
            if width is None:
                tree = getattr(self, "gp_exploration_tree", None)
                branches = getattr(tree, "branches", {}).values()
                width = next((branch_opening_width(b) for b in branches
                              if b.get("canonical_portal_id") == record.get("id")), None)
            if projected_gate is not None and projected_dest is not None and width:
                bounds = record.get("physical_bounds")
                if not bounds or len(bounds)!=2 or any(point is None for point in bounds):
                    tree = getattr(self, "gp_exploration_tree", None)
                    branches = getattr(tree, "branches", {}).values()
                    updated = next((b for b in branches if b.get("canonical_portal_id")==record["id"]), None)
                    if updated is not None:
                        bounds = (updated.get("map_geometry") or {}).get("physical_bounds") or bounds
                projected_bounds = (None if not bounds else [
                    None if point is None else project(*point)
                    for point in bounds])
                portals.append(dict(id=record["id"], gate=projected_gate,
                                    destination=projected_dest, width=float(width), bounds=projected_bounds,
                                    source_place_id=record.get("source_place_id"),
                                    destination_place_id=record.get("destination_place_id")))
        from global_frontier_place_partition import refine_portal_cut
        origin = message.info.origin.position
        portals = [refine_portal_cut(p, known_free, float(message.info.resolution),
                    (origin.x, origin.y)) for p in portals]
        key = (epoch, int(source_place_id), None if seed_xy is None else tuple(seed_xy), tuple((p['id'], tuple(p['gate']), tuple(p['destination']),
               p['width'], None if not p['bounds'] else tuple(None if b is None else tuple(b) for b in p['bounds'])) for p in portals))
        if key != getattr(self, "_place_partition_key", None):
            origin = message.info.origin.position
            mask, components, label, cuts = partition_place(
                known_free, message.info.resolution, (origin.x, origin.y), seed_xy,
                portals, epoch or 1)
            leaks = leaking_portal_sides(mask, known_free, message.info.resolution,
                                         (origin.x,origin.y), portals)
            if leaks:
                for portal in portals:
                    if int(portal["id"]) in leaks:
                        mask = clip_place_mask_to_portal_side(
                            mask, portal, source_place_id,
                            message.info.resolution, (origin.x, origin.y),
                        )
                # A side clip can sever paths that previously joined remote
                # fragments through the other Place. Retain only the fixed
                # entrance's four-connected component, including its labels.
                mask, components, label, _ = partition_place(
                    mask, message.info.resolution, (origin.x, origin.y),
                    seed_xy, (), epoch or 1)
                leaks = leaking_portal_sides(
                    mask, known_free, message.info.resolution,
                    (origin.x, origin.y), portals,
                )
            if leaks or (entry_portal_id is not None and entry_portal_id not in cuts):
                # A missing entry cut cannot authorize the whole free map.
                # Never dispatch a "local" WI through a known gap in its
                # Place boundary. A later map/boundary refinement can retry.
                mask=np.zeros_like(mask);label=0
            self.current_place_scope_leaking_portal_ids = leaks
            self._place_partition_key = key
            self.current_place_scope_mask = mask
            self.current_place_scope_components = components
            self.current_place_scope_label = label
            self.current_place_scope_id = int(source_place_id)
            self.current_place_scope_epoch = epoch
            self.current_place_scope_portal_ids = cuts
            stamp = getattr(message.header, "stamp", None)
            self.current_place_scope_map_stamp = stamp.to_sec() if stamp is not None else None
            self.current_place_scope_seed_xy = None if seed_xy is None else list(seed_xy)
            self.current_place_scope_seed_source = seed_source
            self.current_place_scope_entry_portal_id = entry_portal_id
            self.current_place_scope_projected_portals = portals
        mask = self.current_place_scope_mask
        self.current_place_scope_frontier_count = int(np.count_nonzero(frontier & mask))
        self.current_place_scope_pending_frontier_count = self.current_place_scope_frontier_count
        self.current_place_scope_frontier_work_evidence = None
        # Counts describe this exact map even when its unchanged free component
        # can reuse the previous mask. Never pair new evidence with an old stamp.
        stamp = getattr(message.header, "stamp", None)
        self.current_place_scope_map_stamp = stamp.to_sec() if stamp is not None else None
        self.current_place_scope_valid = self.current_place_scope_label > 0
        if self.current_place_scope_valid:
            self.current_place_scope_invalidated_reason = None
        self.current_place_scope_message = message
        constraints = getattr(self, "place_navigation_constraints", None)
        if constraints is not None:
            constraints.update_scope(self)
        dfs = getattr(self, "place_dfs", None)
        if dfs is not None:
            dfs.bootstrap(source_place_id)
        return self.current_place_scope_components, self.current_place_scope_label

    def _scope_observation_supports_to_source_place(
        self, supports, components, source_label
    ):
        """Keep local WorkItems owned by the current structural Place.

        ``observation_supports`` is computed from the map-wide frontier mask,
        while WorkItems are durable obligations of one physical Place.  A
        support whose frontier arc belongs to another labelled core must be
        represented by the Portal/graph planner, not attached to the current
        Place.  Zero-labelled throat cells are retained only when the same arc
        also touches the current core; a throat by itself is a Portal concern.
        """
        if not supports or components is None or source_label is None:
            return tuple(supports or ())
        try:
            source_label = int(source_label)
            labels = components.labels
            rows, cols = labels.shape
        except (AttributeError, TypeError, ValueError):
            return tuple(supports or ())
        if source_label <= 0:
            return tuple(supports or ())

        scoped = []
        skipped = 0
        for support in supports:
            positive_labels = set()
            for row, col in getattr(support, "frontier_cells", ()) or ():
                try:
                    row, col = int(row), int(col)
                except (TypeError, ValueError):
                    continue
                if 0 <= row < rows and 0 <= col < cols:
                    label = int(labels[row, col])
                    if label > 0:
                        positive_labels.add(label)
            if positive_labels and positive_labels.issubset({source_label}):
                scoped.append(support)
            else:
                skipped += 1
        self.last_work_item_place_scope_skips += skipped
        return tuple(scoped)

    def _suppress_crossed_portal_supports(self, source_place_id, supports):
        """Remove reverse doorway arcs already represented by a crossed edge.

        ``observation_supports`` is deliberately map-local and can rediscover
        the back of a doorway after a crossing.  Letting that support enter
        the WorkItem ledger creates a false unresolved branch and sends the
        robot back through the same room.  The Portal ledger owns the physical
        identity, so this filter keeps the two ledgers consistent before any
        WorkItem is minted.
        """
        if not supports or source_place_id is None:
            return supports
        portal_ledger = getattr(self, "portal_hypothesis_ledger", None)
        query = (
            None
            if portal_ledger is None
            else getattr(
                portal_ledger, "crossed_reverse_for_destination", None,
            )
        )
        if not callable(query):
            return supports
        memory = getattr(self, "region_memory", None)
        gate_radius = getattr(memory, "portal_entry_merge_radius", None)
        kept = []
        reported = getattr(self, "_crossed_portal_support_reports", None)
        if reported is None:
            reported = set()
            self._crossed_portal_support_reports = reported
        for support in supports:
            edge = query(
                source_place_id,
                getattr(support, "anchor_xy", None),
                getattr(support, "normal_xy", None),
                gate_radius=gate_radius,
            )
            if edge is None:
                kept.append(support)
                continue
            self.last_crossed_portal_support_skips += 1
            signature = (int(source_place_id), int(edge["id"]))
            if signature not in reported:
                reported.add(signature)
                publish = getattr(self, "publish_status", None)
                if callable(publish):
                    publish(
                        "portal_observation_support_suppressed",
                        source_place_id=int(source_place_id),
                        portal_id=int(edge["id"]),
                        anchor=(
                            None
                            if getattr(support, "anchor_xy", None) is None
                            else [
                                round(float(support.anchor_xy[0]), 3),
                                round(float(support.anchor_xy[1]), 3),
                            ]
                        ),
                        normal=(
                            None
                            if getattr(support, "normal_xy", None) is None
                            else [
                                round(float(support.normal_xy[0]), 3),
                                round(float(support.normal_xy[1]), 3),
                            ]
                        ),
                        reason="reverse_side_of_crossed_portal_is_transit",
                    )
        return tuple(kept)

    def sealed_portal_reentry(
        self, gate_xy, destination_xy, map_to_physical_xy=None,
        candidate_source_place_id=None, candidate_destination_place_id=None,
    ):
        """Return a dormant region if this route re-enters through its gate.

        The check is directional: the reverse crossing is a permitted exit
        from a closed room. A confirmed visual target claim remains the sole
        intentional re-entry exception.

        ``candidate_source_place_id`` / ``candidate_destination_place_id`` are
        the durable edge identity of the candidate Portal. When supplied, the
        sealed check only fires for the *same directed edge*, so an adjacent
        doorway within the match radius is not mistaken for a re-entry.
        """
        if self.target_region_claim_active:
            return None
        lookup = getattr(self.region_memory, "sealed_portal_entry", None)
        if lookup is None:
            return None
        physical_gate = None
        physical_destination = None
        if map_to_physical_xy is not None:
            physical_gate = map_to_physical_xy(gate_xy[0], gate_xy[1])
            physical_destination = map_to_physical_xy(
                destination_xy[0], destination_xy[1]
            )
        matched = lookup(
            gate_xy,
            destination_xy,
            physical_gate_xy=physical_gate,
            physical_destination_xy=physical_destination,
            candidate_source_place_id=candidate_source_place_id,
            candidate_destination_place_id=candidate_destination_place_id,
        )
        if matched is None:
            return None
        region, _entry = matched
        self.last_sealed_portal_reentry_skips += 1
        self.last_sealed_portal_reentry_region_id = int(region["id"])
        self.last_sealed_portal_reentry_gate = [
            round(float(gate_xy[0]), 3), round(float(gate_xy[1]), 3),
        ]
        return region

    def _prepare_frontier_selection_context(
        self, message, steps, frontier, unknown, occupied, route_anchor_xy,
        components, now=0.0, map_to_physical_xy=None,
    ):
        """Build the structural-place view used by one selection pass."""
        self._reset_frontier_selection_metrics()
        known_free = ~(unknown | occupied)
        # Geometry baselines must not accidentally inherit an already-created
        # Place from the shared process. Their only durable state, if any, is
        # the explicitly declared endpoint-radius memory.
        if not getattr(self, "place_memory_enabled", True):
            return FrontierSelectionContext(
                known_free=known_free,
                covered_place_reachable=None,
                source_component=None,
                source_label=None,
                source_place_id=None,
                observed_reentry_labels=frozenset(),
                blocked_place_labels=frozenset(),
                place_graph_ready=False,
                source_place_observed=False,
                action_tiers=("unconstrained",),
                work_item_cells={},
                work_item_details={},
                target_observation_work_pending=False,
            )
        covered_place_reachable = None
        source_component = None
        source_label = None
        source_place_id = None
        source_region = None
        observed_reentry_labels = set()
        blocked_place_labels = set()
        place_graph_ready = False
        source_place_observed = False
        target_observation_work_pending = False
        current_place_id = getattr(self, "current_physical_place_id", None)
        if current_place_id is not None:
            current_region = self.region_memory.by_id(current_place_id)
            if current_region is not None and current_region.get("state") in (
                "open", "ready_to_exit", "dormant", "suspended",
            ):
                source_region = current_region
                source_place_id = int(current_region["id"])
                source_place_observed = int(current_region.get("endpoint_observations", 0)) > 0
        target_work = getattr(self, "target_observation_work", None)
        if target_work is not None and source_place_id is not None:
            target_observation_work_pending = bool(
                target_work.has_pending(source_place_id)
            )
        if components is not None and not self.target_region_claim_active:
            closed_labels = self.region_memory.dormant_component_labels(
                components.epoch
            )
            source_component = self.component_at_map_position(
                message,
                components,
                known_free,
                route_anchor_xy[0],
                route_anchor_xy[1],
            )
            source_label = (
                None if source_component is None else int(source_component["label"])
            )
            place_graph_ready = source_label is not None and source_label > 0
            if place_graph_ready and source_region is None:
                _source_tier, source_region = self.region_memory.candidate_tier(
                    route_anchor_xy[0],
                    route_anchor_xy[1],
                    0.0,
                    component=source_component,
                )
                source_place_id = (
                    None
                    if source_region is None
                    or not hasattr(self.region_memory, "by_id")
                    else int(source_region["id"])
                )
            if source_region is not None:
                source_place_observed = bool(
                    source_region.get("state") in (
                        "open", "ready_to_exit", "dormant", "suspended",
                    )
                    and (
                        source_region.get("state") == "dormant"
                        or source_region.get("entered_at") is not None
                    )
                    and int(source_region.get("endpoint_observations", 0)) > 0
                )
            observed_reentry_labels = self.region_memory.observed_open_component_labels(
                components.epoch
            )
            # The source place is always traversable while the base occupies
            # it, including when it is already dormant.  A dormant source is
            # transit-only, not a local exploration candidate, but masking it
            # as closed would strand the robot before it can reach its next
            # portal. Every *other* observed or dormant place remains a
            # durable explored barrier.
            if place_graph_ready:
                observed_reentry_labels.discard(source_label)
                blocked_place_labels.discard(source_label)
            blocked_place_labels = set(closed_labels) | observed_reentry_labels
            covered_footprint, anchor_count = self.covered_place_observation_footprint(
                message,
                known_free,
                components,
                route_anchor_xy,
                source_component,
            )
            self.last_covered_place_footprint_cells = int(
                np.count_nonzero(covered_footprint)
            )
            self.last_covered_place_footprint_anchors = int(anchor_count)
            if blocked_place_labels or self.last_covered_place_footprint_cells:
                covered_place_reachable = grid_reachable_without_closed_places(
                    components.labels,
                    steps,
                    source_label,
                    blocked_place_labels,
                    closed_footprint=covered_footprint,
                )
        action_tiers = (
            ("adjacent", "probe", "local")
            if place_graph_ready and source_place_observed
            else (("local", "adjacent") if place_graph_ready else ("unconstrained",))
        )
        work_item_cells = {}
        work_item_details = {}
        ledger = getattr(self, "place_work_items", None)
        if (
            getattr(self, "work_item_memory_enabled", True)
            and
            ledger is not None
            and source_place_id is not None
            and frontier is not None
        ):
            horizon = getattr(self, "scan_observation_horizon", None)
            if horizon is None or horizon <= 0.0:
                horizon = getattr(self, "scan_range_max", None)
            self.last_work_item_sensor_horizon_m = horizon
            partition = self._update_place_partition(
                message, known_free, frontier, source_place_id, route_anchor_xy,
                getattr(components, "epoch", None))
            ownership_components, ownership_label = (
                partition if partition is not None else (components, source_label))
            scope_mask = getattr(self, "current_place_scope_mask", None) if partition is not None else None
            self.current_place_scope_observed_at = float(now)
            transfer = getattr(ledger, "transfer_observation_work_to_place", None)
            if scope_mask is not None and callable(transfer):
                def contains_boundary(physical):
                    xy = self.transform_xy(message.header.frame_id or "map", "odom", *physical)
                    if xy is None:
                        return False
                    col = int(np.floor((xy[0]-message.info.origin.position.x)/message.info.resolution))
                    row = int(np.floor((xy[1]-message.info.origin.position.y)/message.info.resolution))
                    return (0 <= row < scope_mask.shape[0] and 0 <= col < scope_mask.shape[1]
                            and bool(scope_mask[row,col]))
                moved = transfer(source_place_id, contains_boundary, now)
                if moved:
                    self.publish_status("place_work_items_rebound", place_id=int(source_place_id),
                                        moved_work_items=moved, reason="certified_slam_place_ownership")
            from global_frontier_work_item_map_evidence import settle_observed_place_work
            settle_observed_place_work(self, message, known_free, unknown, scope_mask,
                                       source_place_id, now)
            supports = observation_supports(
                frontier if scope_mask is None else frontier & scope_mask,
                unknown,
                cell_xy=lambda row, col: self.cell_xy(message, row, col),
                map_to_physical_xy=map_to_physical_xy,
                resolution=message.info.resolution,
                sensor_horizon_m=horizon,
                occupied=occupied,
            )
            supports = self._scope_observation_supports_to_source_place(
                supports,
                ownership_components,
                ownership_label,
            )
            supports = self._suppress_crossed_portal_supports(
                source_place_id,
                supports,
            )
            if getattr(self, "wi_quality_filter_enabled", False) or getattr(self, "pass_policy_enabled", False):
                occupied_mask = (~np.asarray(known_free, dtype=bool)) & (~np.asarray(unknown, dtype=bool))
            else:
                occupied_mask = None
            if getattr(self, "wi_quality_filter_enabled", False):
                from global_frontier_grid import conservative_clearance_cells
                from global_frontier_pass_policy import filter_frontier_supports
                protected_portal_rc = []
                portal_ledger = getattr(self, "portal_hypothesis_ledger", None)
                if portal_ledger is not None:
                    map_frame = getattr(getattr(message, "header", None), "frame_id", "map") or "map"
                    res_m = max(1e-6, float(message.info.resolution))
                    ox = float(message.info.origin.position.x)
                    oy = float(message.info.origin.position.y)
                    for rec in portal_ledger.snapshot() or ():
                        if (
                            not isinstance(rec, dict)
                            or rec.get("source_place_id") != int(source_place_id)
                            or rec.get("exploration_suppressed", False)
                        ):
                            continue
                        gxy = rec.get("gate_xy") or rec.get("xy") or rec.get("gate_odom")
                        if gxy is None:
                            continue
                        try:
                            if rec.get("gate_odom") is not None and gxy is rec.get("gate_odom") and hasattr(self, "transform_xy"):
                                mxy = self.transform_xy(map_frame, "odom", float(gxy[0]), float(gxy[1]))
                            elif hasattr(self, "transform_xy") and rec.get("gate_xy") is not None:
                                mxy = self.transform_xy(map_frame, "odom", float(gxy[0]), float(gxy[1]))
                            else:
                                mxy = (float(gxy[0]), float(gxy[1]))
                        except Exception:
                            mxy = None
                        if mxy is None:
                            continue
                        pc = int(math.floor((float(mxy[0]) - ox) / res_m))
                        pr = int(math.floor((float(mxy[1]) - oy) / res_m))
                        if 0 <= pr < known_free.shape[0] and 0 <= pc < known_free.shape[1]:
                            protected_portal_rc.append((pr, pc))
                strict_scope_mask = scope_mask
                if occupied_mask is not None and hasattr(self, "inflate"):
                    clr_cells = conservative_clearance_cells(
                        float(getattr(self, "clearance", 0.45)),
                        float(message.info.resolution),
                    )
                    strict_free_mask = np.asarray(known_free, dtype=bool) & (~self.inflate(occupied_mask, clr_cells))
                    strict_scope_mask = (
                        strict_free_mask
                        if scope_mask is None
                        else (strict_free_mask & np.asarray(scope_mask, dtype=bool))
                    )
                semantic_hotspot_rc = []
                hotspots_mem = getattr(self, "semantic_hotspots", None)
                if hotspots_mem is not None and source_place_id is not None:
                    map_frame = getattr(getattr(message, "header", None), "frame_id", "map") or "map"
                    res_m = max(1e-6, float(message.info.resolution))
                    ox = float(message.info.origin.position.x)
                    oy = float(message.info.origin.position.y)
                    for cl in hotspots_mem._clusters_by_place.get(int(source_place_id), ()):
                        try:
                            hx, hy = float(cl["x"]), float(cl["y"])
                            if hasattr(self, "transform_xy"):
                                mxy = self.transform_xy(map_frame, "odom", hx, hy)
                            else:
                                mxy = (hx, hy)
                        except Exception:
                            mxy = None
                        if mxy is None:
                            continue
                        hc = int(math.floor((float(mxy[0]) - ox) / res_m))
                        hr = int(math.floor((float(mxy[1]) - oy) / res_m))
                        if 0 <= hr < known_free.shape[0] and 0 <= hc < known_free.shape[1]:
                            semantic_hotspot_rc.append((hr, hc))
                _dfs_obj = getattr(self, "place_dfs", None)
                _dfs_st = () if _dfs_obj is None else tuple(getattr(_dfs_obj, "stack", ()) or ())
                wi_is_child_room = (len(_dfs_st) > 1) if _dfs_st else (int(source_place_id) != 1)
                supports, _dropped_supports = filter_frontier_supports(
                    supports,
                    occupied_mask,
                    message.info.resolution,
                    min_arc_cells=int(getattr(self, "wi_min_arc_cells", 3)),
                    min_support_cells=int(getattr(self, "wi_min_support_cells", 6)),
                    min_gap_width_m=float(getattr(self, "wi_min_gap_width_m", 0.70)),
                    known_free=known_free,
                    unknown=unknown,
                    allowed_viewpoint_mask=strict_scope_mask,
                    corner_filter_enabled=bool(getattr(self, "wi_corner_filter_enabled", True)),
                    corner_radius_m=float(getattr(self, "wi_corner_radius_m", 1.35)),
                    max_corner_arc_span_m=float(getattr(self, "wi_corner_max_arc_span_m", 1.80)),
                    wall_backed_corner_ray_m=float(getattr(self, "wi_wall_backed_corner_ray_m", 1.60)),
                    min_viewpoint_clearance_m=float(getattr(self, "wi_min_wall_clearance_m", 0.75)),
                    protected_portal_rc=tuple(protected_portal_rc),
                    semantic_hotspot_rc=tuple(semantic_hotspot_rc),
                    is_child_room=wi_is_child_room,
                    cell_xy=lambda row, col: self.cell_xy(message, row, col),
                    map_to_physical_xy=map_to_physical_xy,
                )
                drop_counts = {}
                for _d_idx, _d_reason in _dropped_supports:
                    drop_counts[_d_reason] = drop_counts.get(_d_reason, 0) + 1
                self.last_wi_filter_dropped = drop_counts
                self._last_wi_filter_ctx = (
                    tuple(protected_portal_rc),
                    tuple(semantic_hotspot_rc),
                    bool(wi_is_child_room),
                )
            if (
                getattr(self, "pass_policy_enabled", False)
                and str(getattr(self, "lste_state_name", "") or "").upper() == "PASS"
                and source_place_id is not None
            ):
                from global_frontier_pass_policy import evaluate_place_pass_policy
                pass_since = getattr(self, "place_pass_since", {})
                started_at = pass_since.get(int(source_place_id))
                if started_at is None:
                    pass_since[int(source_place_id)] = float(now)
                    pass_dur = 0.0
                else:
                    pass_dur = max(0.0, float(now) - float(started_at))
                belief = getattr(self, "semantic_place_belief", None)
                place_ev = (
                    None if belief is None
                    else belief.evidence(int(source_place_id))
                )
                dfs = getattr(self, "place_dfs", None)
                dfs_stack = () if dfs is None else tuple(getattr(dfs, "stack", ()) or ())
                portal_ledger = getattr(self, "portal_hypothesis_ledger", None)
                uncrossed = []
                if portal_ledger is not None:
                    for rec in portal_ledger.snapshot() or ():
                        if (
                            isinstance(rec, dict)
                            and rec.get("source_place_id") == int(source_place_id)
                            and not rec.get("exploration_suppressed", False)
                            and int(rec.get("crossing_count", 0) or 0) == 0
                        ):
                            uncrossed.append(rec.get("id"))
                tasks_by_node = getattr(self, "portal_authentication_by_node", None) or {}
                place_node_ids = {
                    int(nid) for nid, t in tasks_by_node.items()
                    if (
                        getattr(t, "source_place_id", None) == int(source_place_id)
                        or getattr(t, "suspended_source_place_id", None) == int(source_place_id)
                    )
                }
                gp_tree = getattr(self, "gp_exploration_tree", None)
                pending_gp = []
                if gp_tree is not None:
                    for b in gp_tree.branches.values():
                        if (
                            not isinstance(b, dict)
                            or b.get("authentication_state") != "pending"
                        ):
                            continue
                        b_place = b.get("source_place_id")
                        b_node = b.get("node_id")
                        if b_place is not None:
                            if int(b_place) != int(source_place_id):
                                continue
                        elif tasks_by_node:
                            if b_node is None or int(b_node) not in place_node_ids:
                                continue
                        pending_gp.append(b.get("id"))
                occluded_done = int(source_place_id) in getattr(
                    self, "place_pass_occluded_checked", (),
                )
                policy = evaluate_place_pass_policy(
                    lste_state=getattr(self, "lste_state_name", ""),
                    pass_duration_s=pass_dur,
                    min_pass_seconds=float(getattr(self, "room_pass_min_seconds", 6.0)),
                    max_pass_seconds=float(getattr(self, "room_pass_max_seconds", 8.0)),
                    dfs_stack=dfs_stack,
                    place_evidence=place_ev,
                    supports=supports,
                    known_free=known_free,
                    unknown=unknown,
                    occupied=occupied_mask,
                    resolution=message.info.resolution,
                    uncrossed_child_portals=uncrossed,
                    pending_gp_branches=pending_gp,
                    occluded_check_done=occluded_done,
                    place_sus_locked=(
                        int(source_place_id)
                        in getattr(self, "place_sus_locked", ())
                    ),
                    max_ray_m=float(getattr(self, "pass_wall_backed_ray_m", 2.2)),
                    corridor_min_unknown_cells=int(
                        getattr(self, "pass_corridor_min_unknown_cells", 30)
                    ),
                )
                pass_sigs = getattr(self, "_pass_policy_last_sig_by_place", None)
                if pass_sigs is None:
                    pass_sigs = self._pass_policy_last_sig_by_place = {}
                pass_sig = (
                    str(policy["mode"]),
                    bool(policy["fast_exit"]),
                    bool(policy["corridor_extending"]),
                    len(policy["prune_indices"]),
                )
                if pass_sigs.get(int(source_place_id)) != pass_sig:
                    pass_sigs[int(source_place_id)] = pass_sig
                    pub = getattr(self, "publish_status", None)
                    if callable(pub):
                        pub(
                            "place_pass_policy_evaluated",
                            place_id=int(source_place_id),
                            mode=str(policy["mode"]),
                            fast_exit=bool(policy["fast_exit"]),
                            corridor_extending=bool(policy["corridor_extending"]),
                            pass_duration_s=round(float(pass_dur), 2),
                            pruned_count=len(policy["prune_indices"]),
                        )
                if policy["mode"] == "room_pass_occluded_check":
                    checked = getattr(self, "place_pass_occluded_checked", None)
                    if checked is None:
                        checked = self.place_pass_occluded_checked = set()
                    checked.add(int(source_place_id))
                prune_set = set(policy["prune_indices"])
                if prune_set:
                    supports = tuple(
                        s for idx, s in enumerate(supports)
                        if idx not in prune_set
                    )
                if policy["fast_exit"]:
                    prune_fn = getattr(ledger, "prune_frontier_observations", None)
                    if callable(prune_fn):
                        prune_fn(source_place_id, now, reason="room_pass_fast_exit")
                    exited = getattr(self, "place_pass_exited", None)
                    if exited is None:
                        exited = self.place_pass_exited = set()
                    exited.add(int(source_place_id))
                    self.publish_status(
                        "place_pass_fast_exit_triggered",
                        place_id=int(source_place_id),
                        pass_duration_s=round(pass_dur, 2),
                        wall_backed_count=len(policy["wall_backed_indices"]),
                        reason="sustained_pass_no_positive_clues",
                    )
            active_sus_hotspots = ()
            hs_map = getattr(self, "_active_sus_hotspot_xys_by_place", None)
            if hs_map is None:
                hs_map = self._active_sus_hotspot_xys_by_place = {}
            if (
                source_place_id is not None
                and int(source_place_id) in getattr(self, "place_sus_locked", ())
            ):
                _dfs = getattr(self, "place_dfs", None)
                _dfs_stack = () if _dfs is None else tuple(getattr(_dfs, "stack", ()) or ())
                _hotspots = getattr(self, "semantic_hotspots", None)
                if len(_dfs_stack) > 1 and _hotspots is not None:
                    _pose = getattr(self, "pose_odom", None)
                    if _pose is not None:
                        _hotspots.mark_observed_from_pose(
                            int(source_place_id),
                            (float(_pose.x), float(_pose.y)),
                            float(_pose.theta),
                            now,
                        )
                    active_sus_hotspots = _hotspots.uninspected_clusters(
                        int(source_place_id), min_hits=2, max_clusters=3,
                    )
                    if active_sus_hotspots:
                        all_hs = [
                            c for c in _hotspots.clusters(int(source_place_id))
                            if int(c.get("hits", 0)) >= 2
                        ]
                        hs_map[int(source_place_id)] = tuple(
                            (float(c["x"]), float(c["y"])) for c in all_hs
                        )
                    else:
                        hs_map.pop(int(source_place_id), None)
                else:
                    hs_map.pop(int(source_place_id), None)
            elif source_place_id is not None:
                hs_map.pop(int(source_place_id), None)
            work_item_cells, work_item_details = ledger.reconcile(
                source_place_id,
                supports,
                now=now,
            )
            if (
                getattr(self, "wi_quality_filter_enabled", False)
                and bool(getattr(self, "wi_corner_filter_enabled", True))
                and occupied_mask is not None
                and hasattr(ledger, "prune_corner_work_items")
            ):
                from global_frontier_pass_policy import anchor_is_corner_dead_end
                _p_portals, _p_hs, _p_child = getattr(
                    self, "_last_wi_filter_ctx", ((), (), False)
                )
                _kept_rc = []
                for _sup in supports or ():
                    _fc = getattr(_sup, "frontier_cells", ()) or ()
                    if _fc:
                        _kept_rc.append((
                            sum(c[0] for c in _fc) / float(len(_fc)),
                            sum(c[1] for c in _fc) / float(len(_fc)),
                        ))
                _map_frame = getattr(getattr(message, "header", None), "frame_id", "map") or "map"
                _res_m = max(1e-6, float(message.info.resolution))
                _ox = float(message.info.origin.position.x)
                _oy = float(message.info.origin.position.y)
                _corner_rad = float(getattr(self, "wi_corner_radius_m", 1.35))

                def _eval_corner_item(wi_item):
                    anc = wi_item.get("anchor_xy")
                    if anc is None:
                        return None
                    try:
                        ax, ay = float(anc[0]), float(anc[1])
                        if hasattr(self, "transform_xy"):
                            mxy = self.transform_xy(_map_frame, "odom", ax, ay)
                        else:
                            mxy = (ax, ay)
                    except Exception:
                        mxy = None
                    if mxy is None:
                        return None
                    arc_r = (float(mxy[1]) - _oy) / _res_m
                    arc_c = (float(mxy[0]) - _ox) / _res_m
                    nrm_rc = None
                    nrm = wi_item.get("normal_xy")
                    if nrm is not None:
                        try:
                            nx, ny = float(nrm[0]), float(nrm[1])
                            if hasattr(self, "transform_xy"):
                                o_m = self.transform_xy(_map_frame, "odom", 0.0, 0.0)
                                n_m = self.transform_xy(_map_frame, "odom", nx, ny)
                                if o_m is not None and n_m is not None:
                                    dnx = float(n_m[0]) - float(o_m[0])
                                    dny = float(n_m[1]) - float(o_m[1])
                                    nlen = math.hypot(dnx, dny)
                                    if nlen > 1e-6:
                                        nrm_rc = (dny / nlen, dnx / nlen)
                            else:
                                nlen = math.hypot(nx, ny)
                                if nlen > 1e-6:
                                    nrm_rc = (ny / nlen, nx / nlen)
                        except Exception:
                            nrm_rc = None
                    return anchor_is_corner_dead_end(
                        (arc_r, arc_c),
                        nrm_rc,
                        known_free,
                        unknown,
                        occupied_mask,
                        _res_m,
                        corner_radius_m=_corner_rad,
                        protected_portal_rc=_p_portals,
                        semantic_hotspot_rc=_p_hs,
                        is_child_room=_p_child,
                        active_frontier_rc=tuple(_kept_rc),
                    )

                _pruned_items = ledger.prune_corner_work_items(
                    source_place_id, _eval_corner_item, now=now,
                )
                if _pruned_items:
                    _drops = dict(getattr(self, "last_wi_filter_dropped", {}) or {})
                    for _pid, _preason in _pruned_items:
                        _drops[_preason] = _drops.get(_preason, 0) + 1
                    self.last_wi_filter_dropped = _drops
                _drop_now = dict(getattr(self, "last_wi_filter_dropped", {}) or {})
                if _drop_now or _pruned_items:
                    _cf_sigs = getattr(self, "_wi_corner_filter_sig_by_place", None)
                    if _cf_sigs is None:
                        _cf_sigs = self._wi_corner_filter_sig_by_place = {}
                    _cf_sig = (
                        tuple(sorted(_drop_now.items())),
                        tuple(_pid for _pid, _ in _pruned_items),
                    )
                    if _cf_sigs.get(int(source_place_id)) != _cf_sig:
                        _cf_sigs[int(source_place_id)] = _cf_sig
                        _pub = getattr(self, "publish_status", None)
                        if callable(_pub):
                            _pub(
                                "wi_corner_filter_applied",
                                place_id=int(source_place_id),
                                dropped=_drop_now,
                                pruned_ids=[_pid for _pid, _ in _pruned_items],
                            )
            if (
                source_place_id is not None
                and int(source_place_id) in getattr(self, "place_sus_locked", ())
            ):
                _dfs = getattr(self, "place_dfs", None)
                _dfs_stack = () if _dfs is None else tuple(getattr(_dfs, "stack", ()) or ())
                is_child_room = len(_dfs_stack) > 1

                def _hotspot_in_place_scope(physical_xy):
                    if scope_mask is None:
                        return True
                    try:
                        xy = self.transform_xy(
                            message.header.frame_id or "map",
                            "odom",
                            float(physical_xy[0]),
                            float(physical_xy[1]),
                        )
                    except Exception:
                        xy = None
                    if xy is None:
                        return False
                    res = max(1e-3, float(message.info.resolution))
                    col = int(np.floor((xy[0] - message.info.origin.position.x) / res))
                    row = int(np.floor((xy[1] - message.info.origin.position.y) / res))
                    r_cells = max(1, int(math.ceil(0.45 / res)))
                    r0 = max(0, row - r_cells)
                    r1 = min(scope_mask.shape[0], row + r_cells + 1)
                    c0 = max(0, col - r_cells)
                    c1 = min(scope_mask.shape[1], col + r_cells + 1)
                    if r0 >= r1 or c0 >= c1:
                        return False
                    return bool(np.any(scope_mask[r0:r1, c0:c1]))

                hotspots = getattr(self, "semantic_hotspots", None)
                if hotspots is not None:
                    pose = getattr(self, "pose_odom", None)
                    if pose is not None:
                        hotspots.mark_observed_from_pose(
                            int(source_place_id),
                            (float(pose.x), float(pose.y)),
                            float(pose.theta),
                            now,
                        )
                    snap_fn = getattr(ledger, "snapshot", None)
                    resolve_hs = getattr(ledger, "resolve_semantic_hotspot", None)
                    if callable(snap_fn) and callable(resolve_hs):
                        for wi in snap_fn():
                            if (
                                wi.get("kind") != "semantic_hotspot"
                                or int(wi.get("place_id", -1)) != int(source_place_id)
                                or wi.get("state") != "unresolved"
                            ):
                                continue
                            cid = wi.get("hotspot_cluster_id")
                            if (
                                not is_child_room
                                or (
                                    scope_mask is not None
                                    and wi.get("anchor_xy") is not None
                                    and not _hotspot_in_place_scope(wi.get("anchor_xy"))
                                )
                            ):
                                if cid is not None:
                                    hotspots.mark_cluster_exhausted(int(source_place_id), cid)
                                resolve_hs(int(source_place_id), cid, now, reason="hotspot_outside_place_scope")
                                continue
                            cl = hotspots.cluster_by_id(int(source_place_id), cid)
                            if cl is None or cl.get("inspected"):
                                resolve_hs(int(source_place_id), cid, now, reason="hotspot_inspected")
                            elif int(wi.get("attempt_count", 0) or 0) >= 2:
                                hotspots.mark_cluster_exhausted(int(source_place_id), cid)
                                resolve_hs(int(source_place_id), cid, now, reason="hotspot_attempts_exhausted")
                    ensure_hs = getattr(ledger, "ensure_semantic_hotspot", None)
                    synced_ids = []
                    synced_clusters = (
                        tuple(
                            cl for cl in hotspots.uninspected_clusters(
                                int(source_place_id), min_hits=2, max_clusters=3,
                            )
                            if _hotspot_in_place_scope((cl["x"], cl["y"]))
                        )
                        if is_child_room
                        else ()
                    )
                    if callable(ensure_hs):
                        for cl in synced_clusters:
                            dx = float(cl["x"]) - float(cl.get("origin_x", cl["x"]))
                            dy = float(cl["y"]) - float(cl.get("origin_y", cl["y"]))
                            norm = math.hypot(dx, dy)
                            if norm <= 1e-6:
                                normal_xy = (1.0, 0.0)
                            else:
                                normal_xy = (dx / norm, dy / norm)
                            hs_id = ensure_hs(
                                int(source_place_id),
                                cl["id"],
                                (cl["x"], cl["y"]),
                                normal_xy,
                                cl["weight"],
                                now=now,
                            )
                            if hs_id is not None:
                                synced_ids.append(int(hs_id))
                    hs_sigs = getattr(self, "_semantic_hotspot_last_sig_by_place", None)
                    if hs_sigs is None:
                        hs_sigs = self._semantic_hotspot_last_sig_by_place = {}
                    hs_sig = tuple(synced_ids)
                    if synced_ids and hs_sigs.get(int(source_place_id)) != hs_sig:
                        hs_sigs[int(source_place_id)] = hs_sig
                        pub = getattr(self, "publish_status", None)
                        if callable(pub):
                            pub(
                                "semantic_hotspot_wi_synced",
                                place_id=int(source_place_id),
                                hotspot_wis=synced_ids,
                                clusters=[
                                    {
                                        "id": int(c["id"]),
                                        "xy": [round(float(c["x"]), 2), round(float(c["y"]), 2)],
                                        "weight": round(float(c["weight"]), 2),
                                        "labels": list(c.get("labels", ())),
                                    }
                                    for c in synced_clusters
                                ],
                            )
            if scope_mask is not None and self.current_place_scope_map_stamp is not None:
                from global_frontier_work_item_map_evidence import frontier_work_evidence
                proof = frontier_work_evidence(frontier, scope_mask, work_item_cells,
                    work_item_details, self.current_place_scope_map_stamp)
                self.current_place_scope_frontier_work_evidence = proof
                self.current_place_scope_pending_frontier_count = proof["pending_count"]
            for detail in work_item_details.values():
                if detail["match"] == "created":
                    self.last_work_item_created += 1
                elif detail["match"] == "inherited":
                    self.last_work_item_inherited += 1
                elif detail["match"] == "resolved_descendant":
                    self.last_work_item_resolved_descendant_skips += 1
        if (not source_place_observed and source_place_id is not None
                and getattr(self, "current_place_scope_valid", False)):
            from global_frontier_work_item_map_evidence import observe_empty_place_scope
            if observe_empty_place_scope(
                    self, message, known_free, unknown,
                    getattr(self, "current_place_scope_mask", None), source_place_id, now):
                source_place_observed = True
                action_tiers = (("adjacent", "probe", "local") if place_graph_ready
                                else ("unconstrained",))
        pending_entry = getattr(self, "place_entry_rehydration_pending", None)
        if pending_entry is not None:
            try:
                entry_place_id = int(pending_entry)
            except (TypeError, ValueError):
                entry_place_id = None
            if entry_place_id is not None and source_place_id == entry_place_id:
                # This is the architectural handoff from a durable physical
                # transition to snapshot-local observation evidence.  It is
                # deliberately cleared after reconciliation, even when the
                # current snapshot yields zero WorkItems: only then is an
                # empty room an evidence-backed fact rather than a race.
                self.place_entry_rehydration_pending = None
                publish = getattr(self, "publish_status", None)
                if callable(publish):
                    publish(
                        "place_entry_rehydrated",
                        place_id=int(source_place_id),
                        work_item_count=len(work_item_details),
                        portal_probe_count=int(
                            getattr(self, "last_portal_probe_candidates", 0)
                        ),
                        reason="first_snapshot_after_portal_arrival",
                    )
        self.last_source_place_observed = source_place_observed
        self.last_action_tier_order = action_tiers
        return FrontierSelectionContext(
            known_free=known_free,
            covered_place_reachable=covered_place_reachable,
            source_component=source_component,
            source_label=source_label,
            source_place_id=source_place_id,
            observed_reentry_labels=frozenset(observed_reentry_labels),
            blocked_place_labels=frozenset(blocked_place_labels),
            place_graph_ready=place_graph_ready,
            source_place_observed=source_place_observed,
            action_tiers=action_tiers,
            work_item_cells=work_item_cells,
            work_item_details=work_item_details,
            target_observation_work_pending=target_observation_work_pending,
        )
