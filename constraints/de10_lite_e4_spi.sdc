# ==============================================================================
# de10_lite_e4_spi.sdc — Timing Constraints for DE10-Lite E4 Core
# ==============================================================================
create_clock -name clk_50  -period 20.000 [get_ports {MAX10_CLK1_50}]
create_clock -name spi_sck -period 33.333 [get_ports {SPI_SCK}]

derive_clock_uncertainty
set_clock_groups -asynchronous -group {clk_50} -group {spi_sck}

# Phase 2 FT245 Synchronous FIFO (60 MHz): uncomment when switching from SPI
# create_clock -name ft_clk -period 16.667 [get_ports {ft_clkout}]
# set_clock_groups -asynchronous -group {clk_50} -group {ft_clk}
