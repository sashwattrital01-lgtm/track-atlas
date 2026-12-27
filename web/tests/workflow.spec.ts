import { expect, test } from "@playwright/test";

test("Explore clusters and projected coordinates", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "PCA", exact: true }).click();
  await expect(page.getByText("Component 1 →")).toBeVisible();
  await page.locator(".feature .chip").first().click();
  await page.locator(".feature svg[tabindex]").press("ArrowRight");
  await expect(page.locator(".feature .inspect strong")).not.toBeEmpty();
});
