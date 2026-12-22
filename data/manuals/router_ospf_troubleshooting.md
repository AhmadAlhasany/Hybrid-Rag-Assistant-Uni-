# NimbusOS 4.2 OSPFv2 Troubleshooting Guide — NR-9000 Series Routers

> Synthetic operations guide for the Hybrid RAG demo. NimbusOS, NR-9000, and its command examples are fictional but follow standard OSPFv2 behavior.

## Scope and baseline configuration

This guide applies to NimbusOS 4.2 on NR-9000 series routers running OSPFv2 for IPv4. The examples use process ID 1, area 0 (backbone), and GigabitEthernet0/0/1 as the WAN-facing interface.

A working branch router baseline is shown below. Every router in the same area must use a unique router ID, usually a loopback address:

```text
interface Loopback0
 ip address 10.255.0.1 255.255.255.255

interface GigabitEthernet0/0/1
 ip address 10.10.0.1 255.255.255.252
 no shutdown

router ospf 1
 router-id 10.255.0.1
 auto-cost reference-bandwidth 10000
 passive-interface default
 no passive-interface GigabitEthernet0/0/1
 network 10.255.0.1 0.0.0.0 area 0
 network 10.10.0.0 0.0.0.255 area 0
```

NimbusOS defaults to a 100 Mbps OSPF reference bandwidth. If every router is not configured with the same `auto-cost reference-bandwidth`, a 1 Gbps link is treated as cost 1 on one router and cost 10 on another, which causes asymmetric or suboptimal paths. Set the same reference bandwidth on all routers; `10000` gives 1 Gbps links a cost of 10 and 10 Gbps links a cost of 1.

## Healthy neighbor states and verification commands

Use `show ip ospf neighbor` to check adjacency state. On broadcast Ethernet links, a neighbor reaches FULL only with the DR or BDR. Two DROTHER routers remain in 2-WAY, which is normal and expected. On point-to-point links, the neighbor should reach FULL immediately without a DR or BDR.

`show ip ospf interface GigabitEthernet0/0/1` displays the interface area, network type, cost, hello and dead timers, DR/BDR, and authentication settings. `show ip ospf neighbor detail` adds the neighbor router ID, priority, and dead timer. `show ip ospf` confirms the local router ID and confirms that the process is running.

Other useful commands are `show ip protocols` for the list of passive interfaces and network statements, `show ip route ospf` for installed OSPF routes, and `show interface GigabitEthernet0/0/1` for line status, IP address, bandwidth, and MTU.

## Neighbor stuck in INIT

In INIT, the local router has received a Hello from the neighbor but the neighbor has not yet listed the local router ID in its Hello. The usual causes are one-way reachability, a Layer 2 problem, or a filtering device dropping OSPF packets in one direction.

Check the interface with `show interface GigabitEthernet0/0/1` for CRC errors, late collisions, or a down line protocol. Verify that both ends use the same VLAN or untrunked link and that the native VLAN matches on trunk ports. Confirm that ACLs permit IP protocol 89 (OSPF) to multicast group 224.0.0.5, and permit replies to 224.0.0.6 for DR/BDR communication. OSPF packets use multicast TTL 1, so they cannot cross a router that is not running OSPF.

Inspect timers with `show ip ospf interface`. A Hello or Dead interval mismatch means the router may see occasional packets but never forms an adjacency; fix the timers on both ends. Also confirm area IDs match and authentication is configured identically. `debug ip ospf adj` shows Hello processing and state transitions while the test runs; turn it off with `undebug all` immediately afterwards.

## Neighbor stuck in EXSTART or EXCHANGE

A neighbor that reaches EXSTART or EXCHANGE but never becomes FULL is almost always caused by an interface MTU mismatch. In EXSTART, the routers try to elect a master and exchange Database Description (DBD) packets. Each side advertises its interface MTU in the DBD packet. If one link is 1500 bytes and the other is 1400 bytes, the larger-MTU router may ignore the neighbor's DBD packets and the adjacency stalls.

Compare the MTU on both ends with `show interface GigabitEthernet0/0/1` and `show ip ospf interface GigabitEthernet0/0/1`. Correct the MTU to the same value on both ends; 1500 is the normal Ethernet value. Also check any tunnel, GRE, or MPLS path in between, because it may reduce the effective MTU without changing the physical interface MTU.

As a temporary lab-only workaround, `ip ospf mtu-ignore` under the interface allows the adjacency to form despite the mismatch. It does not fix the underlying MTU problem and should not be left on a production link without a change record. Remove it after matching the MTU.

Less common causes of an EXSTART/EXCHANGE stall are duplicate router IDs and severe packet loss affecting large DBD packets. Run `show ip ospf` and `show ip ospf neighbor detail` on both routers to compare router IDs; a duplicate can cause the adjacency to reset repeatedly. Use `debug ip ospf adj` briefly if MTU and router IDs are already correct.

## Missing neighbor or neighbor stuck in DOWN

If no neighbor appears at all, start at Layer 1 and work upward. Confirm the interface is up with `show ip interface brief`, that the two ends are in the same subnet, and that the subnet mask matches on broadcast links. On broadcast Ethernet, a mask mismatch can leave one side sending Hellos that the other rejects.

Next check the OSPF configuration. The network statements or interface activation must include the link, both sides must use the same area ID, and both must agree on whether the area is normal, stub, or not-so-stubby. Run `show running-config | section router ospf` and compare the area declarations on both routers.

Check for a passive interface. If `passive-interface default` is configured, every interface stops sending Hellos unless it is explicitly excluded with `no passive-interface GigabitEthernet0/0/1`. `show ip ospf interface GigabitEthernet0/0/1` reports `Passive` when the interface is suppressed, and `show ip protocols` lists the passive interfaces. Remove the passive setting on the link that must form an adjacency.

Finally, verify timers and authentication. Broadcast and point-to-point links default to Hello 10 seconds and Dead 40 seconds; NBMA links default to Hello 30 seconds and Dead 120 seconds. A mismatch prevents adjacency. Authentication mismatch is silent because the router discards unauthenticated packets, so compare the interface and area authentication settings with `show ip ospf interface` on both ends.

## Authentication and timer mismatches

NimbusOS supports plain-text and MD5 OSPF authentication. For MD5, enable authentication in the area or on the interface, then define the same key ID and key string on both ends:

```text
interface GigabitEthernet0/0/1
 ip ospf authentication message-digest
 ip ospf message-digest-key 1 md5 ReplaceWithStrongKey
```

If MD5 authentication is enabled on only one side, Hellos from the other side are dropped and the neighbor never leaves DOWN. If the key ID differs, or the key string contains a typo, the result is the same. Use `show ip ospf interface GigabitEthernet0/0/1` to confirm that message-digest authentication is enabled, and compare key IDs in `show running-config | section interface GigabitEthernet0/0/1` on both ends. Plain-text authentication uses `ip ospf authentication` without message-digest; mixing plain-text and MD5 also fails.

Do not change hello or dead timers on just one router. If a design requires non-default timers, configure identical `ip ospf hello-interval` and `ip ospf dead-interval` values on both ends of the link. Remember that any timer change resets the adjacency.

## Network type and DR/BDR behavior

Ethernet interfaces default to the broadcast network type. On a link that connects exactly two routers, configure `ip ospf network point-to-point` under the interface on both ends. Point-to-point links skip DR/BDR election, converge faster, and show `FULL/ -` in `show ip ospf neighbor`.

If only one end is set to point-to-point while the other remains broadcast, adjacency behavior becomes inconsistent and the neighbor can remain in INIT or flap. Both ends must use the same network type. Also note that mismatched network types can make the DR/BDR fields look wrong in `show ip ospf interface`, so compare the `Network Type` line on both routers.

DR election is not preemptive. The router with the highest interface priority becomes DR, with the highest router ID breaking a tie; the default priority is 1, and priority 0 means the interface can never be DR or BDR. After changing priorities, run `clear ip ospf process` only during a maintenance window because it resets all adjacencies on the router.

## Routes missing from the routing table

If neighbors are FULL but expected routes are absent from `show ip route ospf`, check the route advertisements first. `show ip ospf database` lists the router LSAs and network LSAs for the area. A network that is not advertised under `router ospf` cannot be learned by neighbors.

Next check area boundaries and summarization. A router connected only to area 1 must have an area 0 adjacency or a virtual link to inject inter-area routes correctly; a non-backbone area cannot transit traffic between two other areas. Confirm that no `area range` or `summary-address` command is filtering the prefix more broadly than intended. Compare costs with `show ip ospf interface` on each router to see why one path is preferred over another.

For missing default routes, check whether `default-information originate` is configured on the router that has the default route. Without `always`, the default is advertised only while the originating router has a default route in its own table.

## Structured troubleshooting workflow

1. Run `show ip ospf neighbor` and record the state: DOWN/missing, INIT, 2-WAY, EXSTART, EXCHANGE, LOADING, or FULL. Remember that 2-WAY between DROTHERs on broadcast links is normal.
2. Run `show ip ospf interface brief` and `show ip protocols` to confirm the link is not passive and is in the intended area.
3. For INIT, check Layer 1/2 errors, ACLs for IP protocol 89, multicast 224.0.0.5 and 224.0.0.6, timers, and one-way reachability.
4. For EXSTART or EXCHANGE, compare interface MTU on both ends first, then router IDs, then packet loss.
5. For missing neighbors, compare area, subnet mask, network type, timers, and authentication on both ends.
6. When configuration looks correct, enable `debug ip ospf adj` only for the duration of the test, capture the transitions, then disable it with `undebug all`.
7. Escalate with the outputs of `show ip ospf neighbor detail`, `show ip ospf interface`, `show interface`, `show ip route ospf`, and the relevant `show log | include OSPF` entries.
